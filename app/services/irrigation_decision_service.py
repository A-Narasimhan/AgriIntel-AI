"""
Evidence-grounded, weather-aware irrigation decision-support engine.

Applies explicit, inspectable rules over:
- Crop type
- Crop growth stage
- Location
- Retrieved agronomic evidence chunks (curated knowledge base)
- Current weather and 3-day forecast (Open-Meteo)

Strict safety guarantees:
- Returns exactly one of:
  1. irrigation_recommended
  2. irrigation_can_be_deferred
  3. additional_information_required
- Never invents soil moisture percentages or sensor measurements.
- Never issues irrigation recommendations based solely on rainfall forecasts.
- Safely handles missing location, missing growth stage, or unavailable weather.
"""

import re
from typing import List, Optional, Tuple

from app.core.schemas import (
    DecisionRuleResult,
    IrrigationDecisionResponse,
    RetrievedChunk,
    SourceReference,
    WeatherContext,
)
from app.rag.metadata import normalize_crop_name
from app.services.evidence_validation import (
    has_irrigation_action,
    irrigation_stage_matches,
    is_non_advisory_structure,
)

SOIL_MOISTURE_NOTICE = (
    "No field soil moisture sensor measurement is available. This decision support "
    "does not invent or claim measured soil moisture values; verify actual root-zone "
    "soil moisture directly in the field before irrigating."
)

# Explicit weather thresholds used by the decision rules.
ACTIVE_RAIN_DEFER_MM = 2.0
FORECAST_RAIN_DEFER_MM = 10.0
FORECAST_RAIN_LIKELY_MM = 5.0
FORECAST_PROBABILITY_LIKELY_PCT = 60.0
FORECAST_DRY_MAX_MM = 2.0

_OUTCOME_LABELS = {
    "irrigation_recommended": "Irrigation recommended",
    "irrigation_can_be_deferred": "Irrigation can potentially be deferred",
    "additional_information_required": "Additional information required",
}

_CRITICAL_STAGE_PATTERN = re.compile(
    r"\b(?:critical|sensitive|vital|crucial|most\s+sensitive|water\s+stress|"
    r"moisture\s+stress|must\s+not\s+suffer|avoid\s+stress|supplemental\s+irrigation|"
    r"do\s+not\s+allow\s+stress|life[- ]?saving)\b",
    re.IGNORECASE,
)

_MATURITY_WITHHOLD_PATTERN = re.compile(
    r"\b(?:withhold|stop|discontinue|avoid|reduce|no\s+irrigation|drain)\b.{0,80}"
    r"\b(?:matur(?:e|ity)|ripen(?:ing)?|harvest(?:ing)?|boll\s+opening|before\s+harvest)\b|"
    r"\b(?:matur(?:e|ity)|ripen(?:ing)?|harvest(?:ing)?|boll\s+opening)\b.{0,80}"
    r"\b(?:withhold|stop|discontinue|avoid|reduce|no\s+irrigation|drain)\b",
    re.IGNORECASE,
)

# Evidence pattern requiring explicit agronomic guidance to defer/delay/skip/withhold
# irrigation itself in response to rainfall, wet conditions, adequate moisture, or waterlogging.
# Intentionally does NOT match "avoid water stress" or generic "avoid waterlogging".
_RAIN_DEFER_ACTION = (
    r"(?:(?:defer|delay|postpon|skip|withhold|stop|discontinu|suspend|avoid|reduc|omit)"
    r"(?:e|es|ed|ing|ped|ping|red|ring)?\s+(?:the\s+|supplemental\s+)?irrigation"
    r"|do\s+not\s+irrigate|no\s+irrigation"
    r"|irrigation\s+(?:can|may|should|is\s+to)\s+be\s+"
    r"(?:deferred|delayed|postponed|skipped|withheld|suspended|reduced|avoided|omitted|stopped))"
)
_RAIN_DEFER_CONDITION = (
    r"(?:rain(?:fall|y|s)?|precipitation|shower(?:s)?|monsoon|"
    r"wet\s+(?:soil|conditions?|weather|period)|waterlogg(?:ed|ing)|"
    r"excess\s+(?:water|moisture|rain(?:fall)?)|standing\s+water|"
    r"adequate\s+(?:rain(?:fall)?|soil\s+moisture|moisture)|"
    r"sufficient\s+(?:rain(?:fall)?|soil\s+moisture|moisture))"
)
_RAIN_DEFER_EVIDENCE_PATTERN = re.compile(
    rf"\b{_RAIN_DEFER_ACTION}\b.{{0,100}}\b{_RAIN_DEFER_CONDITION}\b|"
    rf"\b{_RAIN_DEFER_CONDITION}\b.{{0,100}}\b{_RAIN_DEFER_ACTION}\b",
    re.IGNORECASE,
)


def _is_maturity_stage(crop_stage: Optional[str]) -> bool:
    if not crop_stage:
        return False
    stage_l = crop_stage.lower()
    return any(term in stage_l for term in ("maturity", "ripening", "harvest"))


def _compute_forecast_rain(weather: Optional[WeatherContext]) -> Tuple[Optional[float], Optional[float]]:
    """Return (total_3day_rain_mm, max_precip_probability_pct) without inventing values."""
    if not weather or not weather.is_available:
        return None, None

    total_rain = weather.total_forecast_rain_mm
    max_prob: Optional[float] = None
    if weather.forecast_days:
        day_rains = [d.precipitation_sum for d in weather.forecast_days if d.precipitation_sum is not None]
        if total_rain is None and day_rains:
            total_rain = round(sum(day_rains), 1)
        probs = [
            d.precipitation_probability_max
            for d in weather.forecast_days
            if d.precipitation_probability_max is not None
        ]
        if probs:
            max_prob = max(probs)

    return total_rain, max_prob


def _evidence_supports_rain_deferral(text: str) -> bool:
    """Return True only when passage explicitly supports deferring irrigation for rain/excess moisture."""
    normalized = " ".join((text or "").split())
    return bool(normalized and _RAIN_DEFER_EVIDENCE_PATTERN.search(normalized))


def _filter_supporting_irrigation_chunks(
    chunks: List[RetrievedChunk],
    crop: str,
    crop_stage: Optional[str],
    query: str,
) -> Tuple[List[RetrievedChunk], bool, bool, bool]:
    """
    Filter chunks to genuine agronomic irrigation evidence matching crop & stage.
    Returns (supporting_chunks, stage_supported, maturity_defer_supported, rain_defer_supported).
    """
    normalized_crop = normalize_crop_name(crop)
    supporting: List[RetrievedChunk] = []
    stage_supported = False
    maturity_defer_supported = False
    rain_defer_supported = False

    for chunk in chunks or []:
        is_maturity_withhold = bool(
            _is_maturity_stage(crop_stage) and _MATURITY_WITHHOLD_PATTERN.search(chunk.text)
        )
        is_rain_defer = _evidence_supports_rain_deferral(chunk.text)
        if not is_maturity_withhold and not is_rain_defer and is_non_advisory_structure(chunk.text):
            continue
        if normalized_crop and normalize_crop_name(chunk.crop) != normalized_crop:
            continue
        if not has_irrigation_action(chunk.text) and not is_maturity_withhold and not is_rain_defer:
            continue
        if crop_stage and not irrigation_stage_matches(chunk.text, query, crop_stage):
            if not is_maturity_withhold:
                continue
        supporting.append(chunk)
        if _CRITICAL_STAGE_PATTERN.search(chunk.text) or has_irrigation_action(chunk.text):
            stage_supported = True
        if _MATURITY_WITHHOLD_PATTERN.search(chunk.text):
            maturity_defer_supported = True
        if is_rain_defer:
            rain_defer_supported = True

    return supporting, stage_supported, maturity_defer_supported, rain_defer_supported


class IrrigationDecisionService:
    """Deterministic rule-based irrigation decision support grounded in evidence and weather."""

    def evaluate(
        self,
        crop: str,
        crop_stage: Optional[str],
        location: Optional[str],
        weather: Optional[WeatherContext],
        chunks: List[RetrievedChunk],
        sources: Optional[List[SourceReference]] = None,
        query: Optional[str] = None,
        field_observation: Optional[str] = None,
    ) -> IrrigationDecisionResponse:
        """
        Evaluate irrigation decision using explicit rules.
        Never fabricates soil moisture readings or acts on weather alone.
        """
        clean_crop = normalize_crop_name(crop) or crop.strip().lower()
        clean_stage = (crop_stage or "").strip() or None
        clean_location = (location or "").strip() or None
        clean_obs = (field_observation or "").strip() or None
        eval_query = (query or f"irrigation schedule for {clean_crop} {clean_stage or ''}").strip()

        missing_inputs: List[str] = []
        rules: List[DecisionRuleResult] = []
        reasons: List[str] = []
        next_steps: List[str] = []

        # Rule 1: Required context — crop growth stage
        if not clean_stage:
            missing_inputs.append("crop_stage")
            rules.append(DecisionRuleResult(
                rule_id="RULE_CROP_STAGE",
                label="Crop growth stage provided",
                status="missing",
                detail="Crop growth stage is required because water-stress sensitivity varies by stage.",
            ))
        else:
            rules.append(DecisionRuleResult(
                rule_id="RULE_CROP_STAGE",
                label="Crop growth stage provided",
                status="met",
                detail=f"Evaluating irrigation guidance for growth stage: '{clean_stage}'.",
            ))

        # Rule 2: Required context — location & live weather + forecast
        if not clean_location:
            missing_inputs.append("location")
            rules.append(DecisionRuleResult(
                rule_id="RULE_LOCATION",
                label="Location provided",
                status="missing",
                detail="Location is required to retrieve local Open-Meteo weather observations and forecast.",
            ))
        else:
            rules.append(DecisionRuleResult(
                rule_id="RULE_LOCATION",
                label="Location provided",
                status="met",
                detail=f"Using location '{clean_location}'.",
            ))

        weather_available = bool(weather and weather.is_available)
        current_rain: Optional[float] = weather.precipitation if weather_available else None
        total_forecast_rain, max_precip_prob = _compute_forecast_rain(weather)
        has_forecast_data = bool(
            weather_available and (total_forecast_rain is not None or (weather and weather.forecast_summary))
        )

        if not weather_available:
            missing_inputs.append("weather_data")
            rules.append(DecisionRuleResult(
                rule_id="RULE_WEATHER_DATA",
                label="Live weather & forecast available",
                status="missing",
                detail=(
                    weather.note
                    if weather and weather.note
                    else "Current weather and forecast data are unavailable."
                ),
            ))
        elif not has_forecast_data:
            missing_inputs.append("weather_forecast")
            if current_rain is None:
                missing_inputs.append("current_precipitation")
            rules.append(DecisionRuleResult(
                rule_id="RULE_WEATHER_DATA",
                label="Live weather & forecast available",
                status="missing",
                detail="Current weather was returned, but 3-day rainfall forecast data is missing.",
            ))
        elif current_rain is None:
            missing_inputs.append("current_precipitation")
            forecast_detail = "Current rain: unknown (not reported — not treated as 0.0 mm)"
            if weather.temperature is not None:
                forecast_detail += f", temp: {weather.temperature}°C"
            if total_forecast_rain is not None:
                forecast_detail += f", 3-day forecast rain: {total_forecast_rain:.1f} mm"
            if max_precip_prob is not None:
                forecast_detail += f" (peak rain probability {max_precip_prob:.0f}%)"
            rules.append(DecisionRuleResult(
                rule_id="RULE_WEATHER_DATA",
                label="Live weather & forecast available",
                status="missing",
                detail=forecast_detail + ".",
            ))
            rules.append(DecisionRuleResult(
                rule_id="RULE_ACTIVE_RAIN",
                label="Active precipitation defer check",
                status="missing",
                detail="Current precipitation is unknown (not reported by the weather provider); not assumed to be 0.0 mm.",
            ))
        else:
            forecast_detail = f"Current rain: {current_rain:.1f} mm"
            if weather.temperature is not None:
                forecast_detail += f", temp: {weather.temperature}°C"
            if total_forecast_rain is not None:
                forecast_detail += f", 3-day forecast rain: {total_forecast_rain:.1f} mm"
            if max_precip_prob is not None:
                forecast_detail += f" (peak rain probability {max_precip_prob:.0f}%)"
            rules.append(DecisionRuleResult(
                rule_id="RULE_WEATHER_DATA",
                label="Live weather & forecast available",
                status="met",
                detail=forecast_detail + ".",
            ))

        # Rule 3: Grounded agronomic evidence (mandatory — never recommend from weather alone!)
        supporting_chunks, stage_supported, maturity_defer_supported, rain_defer_supported = (
            _filter_supporting_irrigation_chunks(
                chunks=chunks,
                crop=clean_crop,
                crop_stage=clean_stage,
                query=eval_query,
            )
        )
        has_evidence = len(supporting_chunks) > 0
        if not has_evidence:
            missing_inputs.append("agronomic_evidence")
            rules.append(DecisionRuleResult(
                rule_id="RULE_AGRONOMIC_EVIDENCE",
                label="Retrieved agronomic irrigation evidence",
                status="missing",
                detail=(
                    f"No validated {clean_crop.capitalize()} irrigation evidence matching the "
                    f"requested stage was retrieved. Decisions are not made from rainfall forecasts alone."
                ),
            ))
        else:
            rules.append(DecisionRuleResult(
                rule_id="RULE_AGRONOMIC_EVIDENCE",
                label="Retrieved agronomic irrigation evidence",
                status="met",
                detail=(
                    f"Found {len(supporting_chunks)} validated {clean_crop.capitalize()} "
                    "irrigation passage(s) in the curated knowledge base."
                ),
            ))

        # Build citations strictly from supporting chunks (reusing pre-enriched SourceReferences when present).
        citations: List[SourceReference] = []
        if sources and has_evidence:
            supporting_keys = {(c.source, c.page) for c in supporting_chunks}
            citations = [
                src for src in sources
                if (src.source_id, src.page) in supporting_keys
            ]
        if has_evidence and not citations:
            citations = [
                SourceReference(
                    source_id=c.source,
                    title=c.title,
                    crop=c.crop,
                    page=c.page,
                    year=c.year,
                    excerpt=" ".join(c.text.split())[:350],
                    regional_scope=c.regional_scope,
                )
                for c in supporting_chunks
            ]

        # If any mandatory input is missing, safely return additional_information_required.
        if missing_inputs:
            reasons.append(
                "Missing required decision inputs: "
                + ", ".join(item.replace("_", " ") for item in missing_inputs)
                + "."
            )
            if not has_evidence:
                reasons.append(
                    "Rainfall forecasts alone are insufficient to recommend or defer irrigation "
                    "without supporting crop- and stage-specific agronomic evidence."
                )
            if "crop_stage" in missing_inputs:
                next_steps.append("Specify the current crop growth stage (e.g. tillering, flowering, pegging, boll formation).")
            if "location" in missing_inputs:
                next_steps.append("Provide your village, town, or district to fetch Open-Meteo weather and 3-day rainfall forecast.")
            if "weather_data" in missing_inputs or "weather_forecast" in missing_inputs:
                next_steps.append("Retry when live weather forecast data is available, or check local rainfall observations.")
            if "current_precipitation" in missing_inputs:
                reasons.append(
                    "Current precipitation observation is missing (unknown) and is not treated as 0.0 mm."
                )
                next_steps.append("Confirm current local rainfall conditions directly before deciding whether to irrigate or defer.")
            if "agronomic_evidence" in missing_inputs:
                next_steps.append(
                    "Consult your local Krishi Vigyan Kendra (KVK) or ICAR extension officer for stage-specific irrigation guidance."
                )
            next_steps.append("Inspect root-zone soil moisture directly in the field (no soil sensor reading is assumed).")

            outcome = "additional_information_required"
            explanation = (
                f"Cannot safely recommend or defer irrigation for {clean_crop.capitalize()} "
                "because required inputs or validated agronomic evidence are missing. "
                "No soil moisture values have been assumed."
            )
            return IrrigationDecisionResponse(
                crop=clean_crop,
                crop_stage=clean_stage,
                location=clean_location,
                outcome=outcome,
                outcome_label=_OUTCOME_LABELS[outcome],
                reasons=reasons,
                explanation=explanation,
                next_steps=next_steps,
                missing_inputs=missing_inputs,
                rules_evaluated=rules,
                soil_moisture_notice=SOIL_MOISTURE_NOTICE,
                field_observation_used=clean_obs,
                weather=weather,
                evidence_grounded=has_evidence,
                sources=citations,
            )

        # All mandatory inputs are present (including non-None current_rain): evaluate rules.
        active_rain_defer = current_rain >= ACTIVE_RAIN_DEFER_MM
        forecast_rain_defer = bool(
            total_forecast_rain is not None
            and (
                total_forecast_rain >= FORECAST_RAIN_DEFER_MM
                or (
                    total_forecast_rain >= FORECAST_RAIN_LIKELY_MM
                    and max_precip_prob is not None
                    and max_precip_prob >= FORECAST_PROBABILITY_LIKELY_PCT
                )
            )
        )
        forecast_ambiguous = bool(
            total_forecast_rain is not None
            and FORECAST_DRY_MAX_MM <= total_forecast_rain < FORECAST_RAIN_DEFER_MM
            and not forecast_rain_defer
        )
        forecast_dry = bool(total_forecast_rain is not None and total_forecast_rain < FORECAST_DRY_MAX_MM)

        rules.append(DecisionRuleResult(
            rule_id="RULE_ACTIVE_RAIN",
            label="Active precipitation defer check",
            status="met" if active_rain_defer else "not_met",
            detail=f"Observed precipitation is {current_rain:.1f} mm (defer check threshold: >= {ACTIVE_RAIN_DEFER_MM:.1f} mm).",
        ))

        if total_forecast_rain is None:
            rules.append(DecisionRuleResult(
                rule_id="RULE_FORECAST_RAIN",
                label="3-day rainfall forecast check",
                status="missing",
                detail="Numeric 3-day precipitation sum is unavailable from the weather provider.",
            ))
        elif forecast_rain_defer:
            prob_text = f", peak probability {max_precip_prob:.0f}%" if max_precip_prob is not None else ""
            rules.append(DecisionRuleResult(
                rule_id="RULE_FORECAST_RAIN",
                label="3-day rainfall forecast check",
                status="met",
                detail=(
                    f"Significant rainfall forecasted ({total_forecast_rain:.1f} mm over 3 days{prob_text}). "
                    "Deferral still requires retrieved agronomic evidence supporting deferral for this crop and stage."
                ),
            ))
        elif forecast_ambiguous:
            rules.append(DecisionRuleResult(
                rule_id="RULE_FORECAST_RAIN",
                label="3-day rainfall forecast check",
                status="not_met",
                detail=(
                    f"Light to moderate rain forecasted ({total_forecast_rain:.1f} mm over 3 days). "
                    "Forecast alone is ambiguous without a soil moisture reading."
                ),
            ))
        else:
            rules.append(DecisionRuleResult(
                rule_id="RULE_FORECAST_RAIN",
                label="3-day rainfall forecast check",
                status="not_met",
                detail=f"Dry outlook forecasted ({total_forecast_rain:.1f} mm over 3 days; below {FORECAST_DRY_MAX_MM:.1f} mm).",
            ))

        # Check maturity withholding rule if stage is maturity/harvesting.
        if _is_maturity_stage(clean_stage):
            rules.append(DecisionRuleResult(
                rule_id="RULE_MATURITY_STAGE",
                label="Maturity-stage irrigation withholding evidence",
                status="met" if maturity_defer_supported else "missing",
                detail=(
                    "Retrieved evidence indicates reducing or withholding irrigation approaching maturity/harvest."
                    if maturity_defer_supported
                    else "Stage is maturity/harvest, but retrieved evidence does not explicitly confirm withholding irrigation."
                ),
            ))
            if maturity_defer_supported:
                outcome = "irrigation_can_be_deferred"
                reasons.append(
                    f"Retrieved {clean_crop.capitalize()} evidence supports withholding or reducing irrigation at '{clean_stage}'."
                )
                if active_rain_defer or forecast_rain_defer:
                    reasons.append("Current or forecasted rainfall further supports deferring irrigation.")
                explanation = (
                    f"Irrigation can potentially be deferred for {clean_crop.capitalize()} at '{clean_stage}' "
                    "based on retrieved agronomic guidance. Confirm field and crop condition before deciding."
                )
                next_steps = [
                    "Check crop maturity signs and field drainage before deciding.",
                    "Confirm actual root-zone soil moisture directly in the field (no sensor data is assumed).",
                    "Review cited sources below and consult your local KVK if unusual drought stress occurs.",
                ]
                return IrrigationDecisionResponse(
                    crop=clean_crop,
                    crop_stage=clean_stage,
                    location=clean_location,
                    outcome=outcome,
                    outcome_label=_OUTCOME_LABELS[outcome],
                    reasons=reasons,
                    explanation=explanation,
                    next_steps=next_steps,
                    missing_inputs=[],
                    rules_evaluated=rules,
                    soil_moisture_notice=SOIL_MOISTURE_NOTICE,
                    field_observation_used=clean_obs,
                    weather=weather,
                    evidence_grounded=True,
                    sources=citations,
                )

        # Deferral using rainfall signals requires explicit agronomic evidence for this crop and stage.
        rain_defer_signal = active_rain_defer or forecast_rain_defer
        if rain_defer_signal:
            rules.append(DecisionRuleResult(
                rule_id="RULE_DEFERRAL_EVIDENCE",
                label="Agronomic deferral evidence for crop & stage",
                status="met" if rain_defer_supported else "missing",
                detail=(
                    f"Retrieved {clean_crop.capitalize()} evidence supports deferring/skipping irrigation under rainfall or excess moisture at '{clean_stage}'."
                    if rain_defer_supported
                    else (
                        f"Observed or forecasted rainfall is present, but retrieved {clean_crop.capitalize()} evidence "
                        f"does not explicitly support deferring irrigation for stage '{clean_stage}'. "
                        "Generic rainfall thresholds are not used to recommend deferral."
                    )
                ),
            ))

        # Evaluate active/forecast rain deferral ONLY when evidence supports deferral.
        if active_rain_defer and rain_defer_supported:
            outcome = "irrigation_can_be_deferred"
            reasons.append(
                f"Active precipitation observed ({current_rain:.1f} mm) at {weather.location or clean_location}."
            )
            reasons.append(
                f"Retrieved {clean_crop.capitalize()} evidence supports deferring irrigation under rainfall/wet conditions at '{clean_stage}' ({len(citations)} cited source(s))."
            )
            explanation = (
                f"Irrigation can potentially be deferred for {clean_crop.capitalize()} at '{clean_stage}' "
                "because active rain is currently observed and retrieved agronomic evidence supports "
                "deferring irrigation under rainfall or excess moisture. Verify standing water, drainage, "
                "and actual root-zone soil moisture once rain stops."
            )
            next_steps = [
                "Re-check rainfall accumulation and actual field soil moisture after the rain event.",
                "Ensure field drainage prevents waterlogging if the crop is sensitive to excess water.",
                "Re-evaluate irrigation if the soil dries during a critical growth stage.",
            ]
        elif forecast_rain_defer and rain_defer_supported:
            outcome = "irrigation_can_be_deferred"
            prob_note = f" (peak probability {max_precip_prob:.0f}%)" if max_precip_prob is not None else ""
            reasons.append(
                f"Forecast indicates {total_forecast_rain:.1f} mm of rain over the next 3 days{prob_note}."
            )
            reasons.append(
                f"Retrieved {clean_crop.capitalize()} evidence supports deferring irrigation when rainfall is expected at '{clean_stage}'."
            )
            reasons.append(
                "Forecast rainfall is uncertain and does not measure current soil moisture; deferral is provisional."
            )
            explanation = (
                f"Irrigation can potentially be deferred briefly for {clean_crop.capitalize()} at '{clean_stage}' "
                "based on retrieved crop- and stage-specific deferral guidance combined with significant expected rainfall. "
                "Do not rely solely on forecast rainfall if the crop already shows visible moisture stress."
            )
            next_steps = [
                "Inspect root-zone soil moisture and check for wilting before deferring.",
                "Monitor the updated Open-Meteo forecast over the next 24–48 hours.",
                "Proceed with irrigation if expected rain does not materialize during a critical stage.",
            ]
        elif rain_defer_signal and not rain_defer_supported:
            outcome = "additional_information_required"
            decision_missing = ["deferral_evidence"]
            if active_rain_defer:
                reasons.append(
                    f"Active precipitation observed ({current_rain:.1f} mm), but retrieved {clean_crop.capitalize()} "
                    f"evidence does not explicitly support deferring irrigation at '{clean_stage}'."
                )
            else:
                prob_note = f" (peak probability {max_precip_prob:.0f}%)" if max_precip_prob is not None else ""
                reasons.append(
                    f"Forecast indicates {total_forecast_rain:.1f} mm of rain over the next 3 days{prob_note}, "
                    f"but retrieved {clean_crop.capitalize()} evidence does not explicitly support deferring "
                    f"irrigation at '{clean_stage}'."
                )
            reasons.append(
                "Generic rainfall thresholds alone are not used to recommend irrigation deferral."
            )
            explanation = (
                f"Additional information is required before recommending or deferring irrigation for "
                f"{clean_crop.capitalize()} at '{clean_stage}'. Rainfall was observed or forecasted, "
                "but the retrieved agronomic evidence does not support deferral for this crop and growth stage."
            )
            next_steps = [
                "Check root-zone soil moisture directly in the field (no soil sensor reading is assumed).",
                "Consult your local Krishi Vigyan Kendra (KVK) or ICAR extension officer for rainfall-based deferral guidance at this stage.",
                "Re-check local rainfall accumulation and crop condition before deciding.",
            ]
            return IrrigationDecisionResponse(
                crop=clean_crop,
                crop_stage=clean_stage,
                location=clean_location,
                outcome=outcome,
                outcome_label=_OUTCOME_LABELS[outcome],
                reasons=reasons,
                explanation=explanation,
                next_steps=next_steps,
                missing_inputs=decision_missing,
                rules_evaluated=rules,
                soil_moisture_notice=SOIL_MOISTURE_NOTICE,
                field_observation_used=clean_obs,
                weather=weather,
                evidence_grounded=True,
                sources=citations,
            )
        elif forecast_dry and stage_supported:
            outcome = "irrigation_recommended"
            reasons.append(
                f"Retrieved {clean_crop.capitalize()} evidence supports irrigation/moisture protection at '{clean_stage}'."
            )
            reasons.append(
                f"Dry 3-day outlook observed ({total_forecast_rain:.1f} mm forecast rain, {current_rain:.1f} mm current rain)."
            )
            explanation = (
                f"Irrigation is recommended for {clean_crop.capitalize()} at '{clean_stage}' pending a field "
                "soil-moisture check, because retrieved agronomic evidence supports maintaining water supply "
                "at this stage and the 3-day weather outlook is dry."
            )
            next_steps = [
                "Verify root-zone soil moisture in the field before starting irrigation (no sensor reading is available).",
                "Follow the irrigation method and timing from the cited ICAR/university source(s).",
                "Avoid over-irrigation and monitor weather updates after irrigating.",
            ]
        else:
            outcome = "additional_information_required"
            if forecast_ambiguous:
                reasons.append(
                    f"Forecast rainfall is moderate/uncertain ({total_forecast_rain:.1f} mm over 3 days); "
                    "without actual soil moisture measurements, a confident recommend/defer call cannot be made."
                )
            else:
                reasons.append(
                    "Forecast precipitation data is incomplete for confirming a dry or wet irrigation window."
                )
            explanation = (
                f"Additional field information is required before recommending or deferring irrigation "
                f"for {clean_crop.capitalize()} at '{clean_stage}'. Rainfall forecasts alone are not "
                "sufficient without observing current soil moisture."
            )
            next_steps = [
                "Check root-zone soil moisture directly in the field (feel method or local soil sensor).",
                "Check whether the crop is showing moisture-stress symptoms (e.g., midday wilting, dry soil cracks).",
                "Re-run after verifying local rainfall accumulation over the past 24–48 hours.",
            ]

        return IrrigationDecisionResponse(
            crop=clean_crop,
            crop_stage=clean_stage,
            location=clean_location,
            outcome=outcome,
            outcome_label=_OUTCOME_LABELS[outcome],
            reasons=reasons,
            explanation=explanation,
            next_steps=next_steps,
            missing_inputs=[],
            rules_evaluated=rules,
            soil_moisture_notice=SOIL_MOISTURE_NOTICE,
            field_observation_used=clean_obs,
            weather=weather,
            evidence_grounded=True,
            sources=citations,
        )


irrigation_decision_service = IrrigationDecisionService()
