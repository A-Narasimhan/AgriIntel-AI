"""
Intent-aware weather selection and spraying condition evaluation.

Ensures weather is fetched only when agronomically relevant to the farmer's
query type and never used to independently diagnose crop diseases.
"""

from dataclasses import dataclass
import re
from typing import List, Optional, Tuple

from app.core.schemas import WeatherContext


DISEASE_WEATHER_DISCLAIMER = (
    "Weather information is supplementary context only and cannot independently "
    "diagnose crop diseases. Confirm symptoms with validated agronomic evidence "
    "or a local KVK/ICAR extension officer."
)

# Operational thresholds for spraying wind/rain caution (not chemical dosage advice).
SPRAY_ACTIVE_RAIN_THRESHOLD_MM = 0.5
SPRAY_FORECAST_RAIN_THRESHOLD_MM = 5.0
SPRAY_HIGH_WIND_THRESHOLD_KMH = 15.0
SPRAY_MODERATE_WIND_THRESHOLD_KMH = 10.0

_SPRAYING_CUE_PATTERN = re.compile(
    r"\b(?:spray(?:ing|ed|s)?|foliar|pesticides?|fungicides?|insecticides?|"
    r"herbicides?|weedicides?|chemical\s+application|tank\s+mix)\b",
    re.IGNORECASE,
)

_EXPLICIT_WEATHER_CUE_PATTERN = re.compile(
    r"\b(?:weather|rain(?:fall|y|ing|s)?|forecast|temperature|temp|humid(?:ity)?|"
    r"wind(?:y|s)?|frost|heat\s*wave|dry\s+spell|storm|monsoon|shower(?:s)?|"
    r"drizzle|today|tomorrow|this\s+week|next\s+few\s+days)\b",
    re.IGNORECASE,
)

_HARVEST_PLANNING_CUE_PATTERN = re.compile(
    r"\b(?:when|today|tomorrow|week|plan(?:ning)?|schedule|timing|dry(?:ing)?|"
    r"rain(?:fall|y)?|forecast|weather|window|postpone|delay|pick(?:ing)?|"
    r"thresh(?:ing)?|moisture|safe\s+to\s+harvest|ready\s+to\s+harvest)\b",
    re.IGNORECASE,
)

_FERTILIZER_WEATHER_CUE_PATTERN = re.compile(
    r"\b(?:when|today|tomorrow|week|rain(?:fall|y)?|forecast|weather|top[- ]?dress(?:ing)?|"
    r"split|schedule|timing|basal|apply|application|foliar|urea|leach(?:ing)?|"
    r"runoff|heavy\s+rain|dry\s+spell|moisture|postpone|delay)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WeatherPolicyDecision:
    """Deterministic decision explaining whether and why weather is requested."""

    should_fetch: bool
    policy: str  # "included" | "skipped_not_relevant" | "location_missing"
    mode: str    # "none" | "irrigation" | "spraying" | "harvesting" | "fertilizer" | "general"
    reason: str
    disease_disclaimer: Optional[str] = None


def evaluate_weather_policy(
    query: str,
    intents: Optional[List[str]] = None,
    location: Optional[str] = None,
) -> WeatherPolicyDecision:
    """
    Determine whether live Open-Meteo weather should be fetched for a query.

    Rules:
    - Pesticide spraying (even on disease/pest queries): fetch for wind/rain assessment.
    - Irrigation: always relevant.
    - Harvesting: fetch when relevant to harvest planning/timing/drying/weather.
    - Fertilizer / nutrient management: fetch only when timing/application/weather is relevant.
    - Disease identification (without spraying or explicit weather ask): do NOT fetch by default.
    - Explicit weather intent or weather cues: fetch.
    """
    q_text = (query or "").strip()
    intent_set = {
        value.strip().lower()
        for value in (intents or [])
        if value and value.strip()
    }
    has_disease = "disease" in intent_set
    has_irrigation = "irrigation" in intent_set
    has_harvesting = "harvesting" in intent_set
    has_fertilizer = "nutrient_management" in intent_set or "nutrient" in intent_set
    has_weather_intent = "weather" in intent_set

    has_spraying_cue = bool(_SPRAYING_CUE_PATTERN.search(q_text))
    has_explicit_weather = bool(_EXPLICIT_WEATHER_CUE_PATTERN.search(q_text))
    has_harvest_planning = bool(_HARVEST_PLANNING_CUE_PATTERN.search(q_text))
    has_fertilizer_weather = bool(_FERTILIZER_WEATHER_CUE_PATTERN.search(q_text))

    disclaimer = DISEASE_WEATHER_DISCLAIMER if has_disease else None

    # Determine relevance & mode first.
    if has_irrigation:
        relevant = True
        mode = "irrigation"
        reason = "Weather and 3-day rainfall forecast are relevant for irrigation planning."
    elif has_spraying_cue:
        relevant = True
        mode = "spraying"
        reason = "Wind and rainfall conditions are relevant for evaluating pesticide or foliar spraying safety."
    elif has_harvesting:
        if has_harvest_planning or has_explicit_weather:
            relevant = True
            mode = "harvesting"
            reason = "Weather and rainfall outlook are relevant for harvest planning and drying."
        else:
            relevant = False
            mode = "none"
            reason = (
                "Generic weather was skipped because this query asks about general harvest "
                "or maturity indicators rather than weather-dependent harvest planning."
            )
    elif has_fertilizer:
        if has_fertilizer_weather or has_explicit_weather:
            relevant = True
            mode = "fertilizer"
            reason = "Rainfall and weather conditions are relevant when planning fertilizer application timing."
        else:
            relevant = False
            mode = "none"
            reason = (
                "Generic weather was skipped because this query asks about static nutrient "
                "or deficiency information rather than weather-sensitive fertilizer application."
            )
    elif has_disease and not has_explicit_weather:
        relevant = False
        mode = "none"
        reason = (
            "Generic weather is not fetched by default for disease identification or symptom "
            "queries. Weather conditions cannot independently diagnose crop diseases."
        )
    elif has_weather_intent or has_explicit_weather:
        relevant = True
        mode = "general"
        reason = "Weather context was requested or directly relevant to this query."
    else:
        relevant = False
        mode = "none"
        reason = "Generic weather was skipped because this query does not depend on live weather conditions."

    if not relevant:
        return WeatherPolicyDecision(
            should_fetch=False,
            policy="skipped_not_relevant",
            mode="none",
            reason=reason,
            disease_disclaimer=disclaimer,
        )

    if not location or not location.strip():
        return WeatherPolicyDecision(
            should_fetch=False,
            policy="location_missing",
            mode=mode,
            reason=f"{reason} Provide a location to fetch live Open-Meteo weather data.",
            disease_disclaimer=disclaimer,
        )

    return WeatherPolicyDecision(
        should_fetch=True,
        policy="included",
        mode=mode,
        reason=reason,
        disease_disclaimer=disclaimer,
    )


def build_skipped_weather_context(
    decision: WeatherPolicyDecision,
    location: Optional[str] = None,
) -> WeatherContext:
    """Return a structured non-fetched WeatherContext explaining the policy outcome."""
    return WeatherContext(
        location=(location or "").strip() or "Not specified",
        is_available=False,
        weather_policy=decision.policy,  # type: ignore[arg-type]
        relevance_reason=decision.reason,
        disease_diagnosis_disclaimer=decision.disease_disclaimer,
        note=decision.reason,
    )


def evaluate_spray_conditions(weather: WeatherContext) -> Tuple[str, str]:
    """
    Evaluate operational wind and rain risk for spraying queries.

    Returns (spray_suitability, spray_advisory). Never prescribes chemical products or doses.
    """
    if not weather or not weather.is_available:
        return (
            "unknown",
            "Live wind and rainfall observations are unavailable; check local field conditions before spraying.",
        )

    current_rain = weather.precipitation or 0.0
    current_wind = weather.wind_speed
    forecast_rain = weather.total_forecast_rain_mm
    next_day_rain = (
        weather.forecast_days[0].precipitation_sum
        if weather.forecast_days and weather.forecast_days[0].precipitation_sum is not None
        else None
    )

    if current_rain > SPRAY_ACTIVE_RAIN_THRESHOLD_MM:
        return (
            "avoid_rain",
            f"Active precipitation detected ({current_rain:.1f} mm). Avoid spraying during rain to prevent wash-off and runoff.",
        )

    if (next_day_rain is not None and next_day_rain >= SPRAY_FORECAST_RAIN_THRESHOLD_MM) or (
        forecast_rain is not None and forecast_rain >= SPRAY_FORECAST_RAIN_THRESHOLD_MM
    ):
        rain_ref = (
            f"{next_day_rain:.1f} mm expected on day 1"
            if next_day_rain is not None and next_day_rain >= SPRAY_FORECAST_RAIN_THRESHOLD_MM
            else f"{forecast_rain:.1f} mm expected over 3 days"
        )
        return (
            "avoid_rain",
            f"Rain forecast ({rain_ref}). Consider deferring foliar spraying until a dry window is confirmed locally.",
        )

    if current_wind is not None and current_wind >= SPRAY_HIGH_WIND_THRESHOLD_KMH:
        return (
            "caution_wind",
            f"Elevated wind speed ({current_wind:.1f} km/h). High spray-drift risk; avoid spraying until winds calm.",
        )

    if current_wind is not None and current_wind >= SPRAY_MODERATE_WIND_THRESHOLD_KMH:
        return (
            "caution_wind",
            f"Moderate wind speed ({current_wind:.1f} km/h). Spray with caution to minimize drift; prefer calmer morning or evening hours.",
        )

    details = []
    if current_wind is not None:
        details.append(f"wind {current_wind:.1f} km/h")
    details.append(f"current rain {current_rain:.1f} mm")
    return (
        "favorable",
        f"Observed wind and rain conditions appear relatively calm ({', '.join(details)}). Always confirm local field conditions and product label precautions before spraying.",
    )
