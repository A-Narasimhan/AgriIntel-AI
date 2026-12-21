"""
Agricultural advisory, weather, and interaction dataset API routes.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from datetime import datetime, timezone
from typing import Optional
import uuid

from app.api.auth import get_optional_farmer
from app.core.config import settings
from app.rag.metadata import normalize_crop_name
from app.rag.vector_store import vector_store
from app.core.schemas import (
    AdvisoryRequest,
    AdvisoryResponse,
    FarmerProfile,
    WeatherContext,
    InteractionListResponse,
)
from app.services.query_service import query_service
from app.services.retrieval_service import retrieval_service
from app.services.weather_service import weather_service
from app.services.weather_policy import (
    build_skipped_weather_context,
    evaluate_spray_conditions,
    evaluate_weather_policy,
)
from app.services.irrigation_decision_service import irrigation_decision_service
from app.services.llm_service import llm_service
from app.services.dataset_service import dataset_service

router = APIRouter(tags=["Advisory & Intelligence"])


@router.post("/advisory", response_model=AdvisoryResponse)
async def generate_advisory(
    request: AdvisoryRequest,
    current_farmer: Optional[FarmerProfile] = Depends(get_optional_farmer),
) -> AdvisoryResponse:
    """
    Main Agricultural Advisory pipeline:
    1. Validate query and extract crop, intent, crop stage
    2. Retrieve grounded agricultural evidence chunks (RAG)
    3. Apply intent-aware weather policy (Open-Meteo fetched only when relevant)
    4. Generate grounded LLM advisory adhering to anti-hallucination rules
    5. Run structured irrigation decision support when irrigation intent applies
    6. Persist interaction into SQLite (privately scoped when authenticated)
    """
    # 1. Query understanding & context extraction
    detected_crop, intent, detected_stage = query_service.extract_context(
        query=request.query,
        explicit_crop=request.crop,
        explicit_stage=request.crop_stage,
    )
    detected_intents = query_service.extract_intents(request.query)

    requested_crop = normalize_crop_name(request.crop)
    if requested_crop and requested_crop not in settings.supported_crops:
        raise HTTPException(
            status_code=400,
            detail=(
                f"'{request.crop}' is outside AgriIntel's supported crop scope. "
                f"Supported crops: {', '.join(settings.supported_crops)}."
            ),
        )

    unsupported_query_crop = query_service.extract_unsupported_crop(request.query)
    if unsupported_query_crop:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{unsupported_query_crop.capitalize()} is outside AgriIntel's "
                f"supported crop scope. Supported crops: "
                f"{', '.join(settings.supported_crops)}."
            ),
        )

    query_crop = query_service.extract_query_crop(request.query)
    if request.crop and query_crop and query_crop != detected_crop:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Selected crop '{detected_crop}' conflicts with the crop "
                f"'{query_crop}' named in the question. Please clarify which crop "
                "the advisory should address."
            ),
        )

    if not detected_crop:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not identify the target crop. Please specify one of the supported crops: "
                f"{', '.join(settings.supported_crops)}."
            ),
        )

    # 2. Retrieve agricultural evidence chunks from ChromaDB
    chunks = retrieval_service.retrieve(
    query=request.query,
    crop=detected_crop,
    top_k=settings.default_top_k,
    intent=intent,
    intents=detected_intents,
    growth_stage=detected_stage,
    location=request.location,
)

    # 3. Intent-aware weather retrieval (never fetch generic weather for disease ID by default)
    weather_decision = evaluate_weather_policy(
        query=request.query,
        intents=detected_intents or [intent],
        location=request.location,
    )
    if weather_decision.should_fetch:
        weather_ctx = await weather_service.get_weather(request.location)
        weather_ctx.weather_policy = (
            "included" if weather_ctx.is_available else "unavailable"
        )
        weather_ctx.relevance_reason = weather_decision.reason
        if weather_decision.disease_disclaimer:
            weather_ctx.disease_diagnosis_disclaimer = weather_decision.disease_disclaimer
        if weather_decision.mode == "spraying":
            suitability, spray_note = evaluate_spray_conditions(weather_ctx)
            weather_ctx.spray_suitability = suitability  # type: ignore[assignment]
            weather_ctx.spray_advisory = spray_note
    else:
        weather_ctx = build_skipped_weather_context(weather_decision, request.location)

    weather_included = bool(weather_decision.should_fetch and weather_ctx.is_available)

    # 4. Generate grounded advisory via LLM service
    advisory_text, sources, is_grounded = await llm_service.generate_advisory(
        query=request.query,
        crop=detected_crop,
        location=request.location,
        weather=weather_ctx,
        chunks=chunks,
        crop_stage=detected_stage,
        intent=intent,
        intents=detected_intents,
    )
    coverage_intents = detected_intents or [intent]
    supported_intents, unsupported_intents = llm_service.intent_coverage(
        query=request.query,
        crop=detected_crop,
        location=request.location,
        chunks=chunks,
        crop_stage=detected_stage,
        intents=coverage_intents,
    )
    if unsupported_intents and supported_intents:
        evidence_status = "partial"
    elif unsupported_intents:
        evidence_status = "insufficient"
    else:
        evidence_status = "supported"
    if is_grounded and supported_intents:
        advisory_state = "evidence_supported"
    elif supported_intents or sources:
        advisory_state = "limited_evidence_precaution"
    else:
        advisory_state = "no_safe_recommendation"

    # 4b. Structured weather-aware irrigation decision support when irrigation intent applies
    irrigation_decision = None
    if intent == "irrigation" or "irrigation" in (detected_intents or []):
        irrigation_decision = irrigation_decision_service.evaluate(
            crop=detected_crop,
            crop_stage=detected_stage,
            location=request.location,
            weather=weather_ctx,
            chunks=chunks,
            sources=sources,
            query=request.query,
        )

    # 5. Persist interaction (privately scoped to farmer when authenticated)
    interaction_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()
    if irrigation_decision is not None:
        irrigation_decision.interaction_id = interaction_id
        irrigation_decision.timestamp = timestamp

    try:
        dataset_service.log_interaction(
            interaction_id=interaction_id,
            timestamp=timestamp,
            query=request.query,
            crop=detected_crop,
            location=request.location,
            intent=intent,
            crop_stage=detected_stage,
            weather=weather_ctx,
            advisory=advisory_text,
            evidence_grounded=is_grounded,
            sources=sources,
            farmer_id=current_farmer.farmer_id if current_farmer else None,
            weather_policy=weather_ctx.weather_policy,
            irrigation_decision=(
                irrigation_decision.model_dump(mode="json")
                if irrigation_decision is not None
                else None
            ),
        )
    except Exception as e:
        print(f"Warning: Failed to log interaction to SQLite: {e}")

    return AdvisoryResponse(
        interaction_id=interaction_id,
        timestamp=timestamp,
        query=request.query,
        crop=detected_crop,
        location=request.location,
        intent=intent,
        intents=detected_intents,
        supported_intents=supported_intents,
        unsupported_intents=unsupported_intents,
        evidence_status=evidence_status,
        advisory_state=advisory_state,
        crop_stage=detected_stage,
        weather=weather_ctx,
        weather_included=weather_included,
        weather_policy=weather_ctx.weather_policy,
        weather_reason=weather_decision.reason,
        irrigation_decision=irrigation_decision,
        advisory=advisory_text,
        sources=sources,
        evidence_grounded=is_grounded,
    )


@router.get("/weather", response_model=WeatherContext)
async def get_weather_context(
    location: str = Query(..., min_length=2, description="City, town, or district name (e.g. Warangal)")
) -> WeatherContext:
    """
    Fetch real-time agricultural weather and 3-day forecast for a given location.
    """
    return await weather_service.get_weather(location)


@router.get("/interactions/export")
def export_interactions(
    format: str = Query("jsonl", description="Export format: 'jsonl' or 'csv'"),
    crop: Optional[str] = Query(None, description="Filter by crop name (case-insensitive)."),
    intent: Optional[str] = Query(None, description="Filter by detected intent (case-insensitive)."),
    evidence_grounded: Optional[bool] = Query(None, description="Filter by grounding status."),
) -> Response:
    """
    Export logged farmer interactions as JSONL or CSV for dataset evaluation.

    Applies the same crop, intent, and evidence_grounded filters as the
    inspection endpoint. Records are never modified or deleted by this endpoint.

    Supported formats:
    - jsonl: newline-delimited JSON, one record per line
    - csv:   RFC-4180-compatible CSV with a stable header row
    """
    fmt = format.lower().strip()
    if fmt not in ("jsonl", "csv"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported export format '{format}'. Use 'jsonl' or 'csv'.",
        )

    if fmt == "jsonl":
        content = dataset_service.export_jsonl(
            crop=crop,
            intent=intent,
            evidence_grounded=evidence_grounded,
            only_public=True,
        )
        return Response(
            content=content,
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": "attachment; filename=\"interactions.jsonl\"",
            },
        )
    else:
        content = dataset_service.export_csv(
            crop=crop,
            intent=intent,
            evidence_grounded=evidence_grounded,
            only_public=True,
        )
        return Response(
            content=content,
            media_type="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=\"interactions.csv\"",
            },
        )


@router.get("/interactions", response_model=InteractionListResponse)
def list_logged_interactions(
    limit: int = Query(20, ge=1, le=200, description="Maximum records to return (1–200)."),
    offset: int = Query(0, ge=0, description="Number of records to skip."),
    crop: Optional[str] = Query(None, description="Filter by crop name (case-insensitive)."),
    intent: Optional[str] = Query(None, description="Filter by detected intent (case-insensitive)."),
    evidence_grounded: Optional[bool] = Query(None, description="Filter by grounding status."),
) -> InteractionListResponse:
    """
    Retrieve anonymous/public logged interactions for dataset inspection and evaluation.

    Private farmer-account interactions are excluded from this endpoint; authenticated
    farmers access their own history via GET /farmer/interactions.
    """
    records = dataset_service.list_interactions(
        limit=limit,
        offset=offset,
        crop=crop,
        intent=intent,
        evidence_grounded=evidence_grounded,
        only_public=True,
    )
    total = dataset_service.count_interactions(
        crop=crop,
        intent=intent,
        evidence_grounded=evidence_grounded,
        only_public=True,
    )
    return InteractionListResponse(
        total=total,
        limit=limit,
        offset=offset,
        interactions=records,
    )


@router.get("/crops")
def get_supported_crops():
    """
    List currently supported target crops and configured sources.
    """
    return {
        "supported_crops": settings.supported_crops,
        "total_crops": len(settings.supported_crops),
        "embedding_model": settings.embedding_model_name,
        "chroma_collection": settings.chroma_collection_name,
        "knowledge_base_counts": {
            "total_vectors": vector_store.count(),
            "vectors_by_crop": vector_store.counts_by_crop(
                settings.supported_crops
            ),
        },
    }
