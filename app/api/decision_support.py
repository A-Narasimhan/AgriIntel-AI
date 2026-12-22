"""
Weather-aware, evidence-grounded irrigation decision-support API route.
"""

from datetime import datetime, timezone
from typing import Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException

from app.api.auth import get_optional_farmer
from app.core.config import settings
from app.core.schemas import (
    FarmerProfile,
    IrrigationDecisionRequest,
    IrrigationDecisionResponse,
    WeatherContext,
)
from app.rag.metadata import normalize_crop_name
from app.services.dataset_service import dataset_service
from app.services.irrigation_decision_service import irrigation_decision_service
from app.services.retrieval_service import retrieval_service
from app.services.weather_policy import evaluate_weather_policy, build_skipped_weather_context
from app.services.weather_service import weather_service

router = APIRouter(prefix="/decision-support", tags=["Decision Support"])


@router.post("/irrigation", response_model=IrrigationDecisionResponse)
async def evaluate_irrigation_decision(
    request: IrrigationDecisionRequest,
    current_farmer: Optional[FarmerProfile] = Depends(get_optional_farmer),
) -> IrrigationDecisionResponse:
    """
    Evaluate weather-aware, evidence-grounded irrigation decision support.

    Safely handles missing crop stage, missing location, or unavailable weather
    without inventing soil moisture values or recommending irrigation from
    rainfall forecasts alone.
    """
    crop = normalize_crop_name(request.crop)
    if not crop or crop not in settings.supported_crops:
        raise HTTPException(
            status_code=400,
            detail=(
                f"'{request.crop}' is outside AgriIntel's supported crop scope. "
                f"Supported crops: {', '.join(settings.supported_crops)}."
            ),
        )

    clean_stage = (request.crop_stage or "").strip() or None
    clean_location = (request.location or "").strip() or None
    eval_query = (
        (request.query or "").strip()
        or f"Irrigation schedule and water stress guidance for {crop}"
        + (f" at {clean_stage} stage" if clean_stage else "")
    )

    # 1. Retrieve agronomic irrigation evidence chunks from ChromaDB.
    try:
        chunks = retrieval_service.retrieve(
            query=eval_query,
            crop=crop,
            top_k=settings.default_top_k,
            intent="irrigation",
            intents=["irrigation"],
            growth_stage=clean_stage,
            location=clean_location,
        )
    except Exception as exc:
        print(f"Warning: Retrieval failed during irrigation decision evaluation: {exc}")
        chunks = []

    # 2. Fetch weather + 3-day forecast only when location is provided.
    policy = evaluate_weather_policy(
        query=eval_query,
        intents=["irrigation"],
        location=clean_location,
    )
    if policy.should_fetch:
        weather_ctx: WeatherContext = await weather_service.get_weather(
            clean_location,
            weather_policy=policy.policy,
            relevance_reason=policy.reason,
        )
    else:
        weather_ctx = build_skipped_weather_context(policy, clean_location)

    # 3. Evaluate explicit, evidence-grounded decision rules.
    decision = irrigation_decision_service.evaluate(
        crop=crop,
        crop_stage=clean_stage,
        location=clean_location,
        weather=weather_ctx,
        chunks=chunks,
        query=eval_query,
        field_observation=request.field_observation,
    )

    interaction_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()
    decision.interaction_id = interaction_id
    decision.timestamp = timestamp

    # 4. Persist interaction into the shared SQLite database (scoped to farmer if signed in).
    summary_text = (
        f"### Irrigation Decision Support — {crop.capitalize()}\n"
        f"**Outcome**: {decision.outcome_label}\n\n"
        f"{decision.explanation}\n\n"
        + "\n".join(f"- {r}" for r in decision.reasons)
    )
    try:
        dataset_service.log_interaction(
            interaction_id=interaction_id,
            timestamp=timestamp,
            query=eval_query,
            crop=crop,
            location=clean_location,
            intent="irrigation",
            crop_stage=clean_stage,
            weather=weather_ctx,
            advisory=summary_text,
            evidence_grounded=decision.evidence_grounded,
            sources=decision.sources,
            farmer_id=current_farmer.farmer_id if current_farmer else None,
            weather_policy=weather_ctx.weather_policy,
            irrigation_decision=decision.model_dump(mode="json"),
        )
    except Exception as exc:
        print(f"Warning: Failed to log irrigation decision to SQLite: {exc}")

    return decision
