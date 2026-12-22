"""
Agricultural advisory, weather, and interaction dataset API routes.
"""

from fastapi import APIRouter, HTTPException, Query, Response
from datetime import datetime, timezone
from typing import Optional
import re
import uuid

from app.core.config import settings
from app.rag.metadata import normalize_crop_name
from app.rag.vector_store import vector_store
from app.core.schemas import (
    AdvisoryRequest,
    AdvisoryResponse,
    RetrievedChunk,
    WeatherContext,
    InteractionListResponse,
    RetrievalAlgorithmTrace,
)
from app.services.query_service import query_service
from app.services.retrieval_service import retrieval_service
from app.services.weather_service import weather_service
from app.services.llm_service import llm_service
from app.services.dataset_service import dataset_service

router = APIRouter(tags=["Advisory & Intelligence"])

_BROAD_ADVISORY_INTENTS = (
    "disease",
    "pest",
    "irrigation",
    "nutrient_management",
    "weed",
    "cultivation",
    "harvesting",
)


def _is_broad_advisory_query(query: str) -> bool:
    return query_service.is_broad_advisory_query(query)


def _weather_is_relevant(query: str, intents: list[str]) -> bool:
    """Only attach live weather when the question has an agricultural use for it."""
    if "irrigation" in intents or "weather" in intents:
        return True

    query_lower = query.lower()
    weather_terms = re.search(
        r"\b(?:rain(?:fall|y|ing)?|weather|windy?|humid(?:ity)?|temperature|forecast|"
        r"dry|wet|today|tomorrow|conditions?)\b",
        query_lower,
    )
    spraying = re.search(
        r"\b(?:spray(?:s|ed|ing)?|foliar\s+application)\b",
        query_lower,
    )
    harvesting = "harvesting" in intents
    spray_timing = re.search(
        r"\b(?:when|time|timing|best\s+time)\b",
        query_lower,
    )
    return bool(
        (spraying and (weather_terms or spray_timing))
        or (harvesting and weather_terms)
    )


@router.post("/advisory", response_model=AdvisoryResponse)
async def generate_advisory(request: AdvisoryRequest) -> AdvisoryResponse:
    """
    Main Agricultural Advisory pipeline:
    1. Validate query and extract crop, intent, crop stage
    2. Retrieve grounded agricultural evidence chunks (RAG)
    3. Retrieve real-time weather only when relevant to the query
    4. Generate grounded LLM advisory adhering to anti-hallucination rules
    5. Persist interaction into SQLite interaction dataset
    """
    # 1. Query understanding & context extraction
    detected_crop, intent, detected_stage = query_service.extract_context(
        query=request.query,
        explicit_crop=request.crop,
        explicit_stage=request.crop_stage,
    )
    detected_intents = query_service.extract_intents(request.query)
    broad_advisory_query = (
        detected_intents == ["general"]
        and _is_broad_advisory_query(request.query)
    )
    retrieval_intents = (
        list(_BROAD_ADVISORY_INTENTS)
        if broad_advisory_query
        else detected_intents
    )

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

    query_crops = query_service.extract_query_crops(request.query)
    if len(query_crops) > 1:
        raise HTTPException(
            status_code=400,
            detail=(
                "The question mentions multiple supported crops "
                f"({', '.join(query_crops)}). Please submit one crop per advisory."
            ),
        )
    query_crop = query_crops[0] if query_crops else None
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

    detected_location = (
        request.location.strip()
        if request.location and request.location.strip()
        else query_service.extract_location(request.query)
    )
    detected_disease_terms = query_service.extract_disease_terms(request.query)
    detected_pest_terms = query_service.extract_pest_terms(request.query)
    detected_topics = query_service.extract_topics(request.query)

    # 2. Retrieve agricultural evidence chunks from ChromaDB
    requested_coverage_intents = retrieval_intents or [intent]
    initial_top_k = min(
        20,
        max(
            settings.default_top_k,
            20 if broad_advisory_query else 3 * len(requested_coverage_intents),
            8,
        ),
    )
    retrieval_runs = []

    def retrieve_attempt(
        retrieval_query: str,
        attempt_intents: list[str],
        top_k: int,
    ) -> list[RetrievedChunk]:
        execution = {}
        found = retrieval_service.retrieve(
            query=retrieval_query,
            crop=detected_crop,
            top_k=top_k,
            intent=attempt_intents[0] if attempt_intents else intent,
            intents=attempt_intents,
            growth_stage=detected_stage,
            location=detected_location,
            trace=execution,
        )
        actual_runs = execution.get("retrieval_runs")
        if actual_runs is None and execution:
            actual_runs = [execution]
        for run in actual_runs or []:
            run["query_variant"] = retrieval_query
            retrieval_runs.append(run)
        return found

    def merge_chunks(
        current: list[RetrievedChunk],
        additional: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        merged = list(current)
        seen = {
            chunk.chunk_id
            if chunk.chunk_id
            else (chunk.source, chunk.page, chunk.text)
            for chunk in current
        }
        for chunk in additional:
            key = (
                chunk.chunk_id
                if chunk.chunk_id
                else (chunk.source, chunk.page, chunk.text)
            )
            if key not in seen:
                merged.append(chunk)
                seen.add(key)
        return merged

    trace_data = {
        "query": request.query,
        "crop": detected_crop,
        "intent": intent,
        "crop_stage": detected_stage,
        "location": detected_location,
        "disease_terms": detected_disease_terms,
        "pest_terms": detected_pest_terms,
        "topics": detected_topics,
    }
    chunks = retrieve_attempt(
        request.query,
        requested_coverage_intents,
        initial_top_k,
    )
    _, initially_unsupported = llm_service.intent_coverage(
        query=request.query,
        crop=detected_crop,
        location=detected_location,
        chunks=chunks,
        crop_stage=detected_stage,
        intents=requested_coverage_intents,
    )
    if initially_unsupported:
        retry_intents = [
            requested_intent
            for requested_intent in requested_coverage_intents
            if any(
                missing == requested_intent
                or missing.startswith(f"{requested_intent}_")
                for missing in initially_unsupported
            )
        ] or requested_coverage_intents
        expanded_query = query_service.expanded_retrieval_query(
            request.query,
            detected_crop,
            retry_intents,
        )
        if expanded_query.casefold() != request.query.casefold():
            additional_chunks = retrieve_attempt(
                expanded_query,
                retry_intents,
                20,
            )
            chunks = merge_chunks(chunks, additional_chunks)
    trace_data["retrieval_runs"] = retrieval_runs

    # 3. Retrieve real-time dynamic weather context
    weather_ctx = (
        await weather_service.get_weather(detected_location)
        if _weather_is_relevant(request.query, detected_intents)
        else None
    )

    # 4. Generate grounded advisory via LLM service
    generation_intents = requested_coverage_intents
    advisory_trace = {}
    advisory_text, sources, is_grounded = await llm_service.generate_advisory(
        query=request.query,
        crop=detected_crop,
        location=detected_location,
        weather=weather_ctx,
        chunks=chunks,
        crop_stage=detected_stage,
        intent=intent,
        intents=generation_intents,
        trace=advisory_trace,
    )
    coverage_intents = requested_coverage_intents
    supported_intents, unsupported_intents = llm_service.intent_coverage(
        query=request.query,
        crop=detected_crop,
        location=detected_location,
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
    evidence_grounded = is_grounded and not unsupported_intents
    if evidence_grounded and supported_intents:
        advisory_state = "evidence_supported"
    elif supported_intents or sources:
        advisory_state = "limited_evidence_precaution"
    else:
        advisory_state = "no_safe_recommendation"

    evidence_trace = advisory_trace.get(
        "evidence_validation",
        {
            "status": evidence_status,
            "supported_intents": supported_intents,
            "unsupported_intents": unsupported_intents,
            "decisions": [],
            "final_evidence": [],
        },
    )
    evidence_trace["status"] = evidence_status
    evidence_trace["supported_intents"] = supported_intents
    evidence_trace["unsupported_intents"] = unsupported_intents
    trace_data["evidence_validation"] = evidence_trace
    trace_data["advisory_generation"] = advisory_trace.get(
        "advisory_generation", {}
    )
    recommendations = llm_service.build_actionable_recommendations(
        query=request.query,
        crop=detected_crop,
        location=detected_location,
        chunks=chunks,
        crop_stage=detected_stage,
        intents=supported_intents,
        sources=sources,
    )

    # 5. Persist interaction
    interaction_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    try:
        dataset_service.log_interaction(
            interaction_id=interaction_id,
            timestamp=timestamp,
            query=request.query,
            crop=detected_crop,
            location=detected_location,
            intent=intent,
            crop_stage=detected_stage,
            weather=weather_ctx,
            advisory=advisory_text,
            evidence_grounded=evidence_grounded,
            sources=sources,
        )
    except Exception as e:
        print(f"Warning: Failed to log interaction to SQLite: {e}")

    return AdvisoryResponse(
        interaction_id=interaction_id,
        timestamp=timestamp,
        query=request.query,
        crop=detected_crop,
        location=detected_location,
        intent=intent,
        intents=detected_intents,
        supported_intents=supported_intents,
        unsupported_intents=unsupported_intents,
        evidence_status=evidence_status,
        advisory_state=advisory_state,
        crop_stage=detected_stage,
        weather=weather_ctx,
        advisory=advisory_text,
        recommendations=recommendations,
        sources=sources,
        retrieval_trace=RetrievalAlgorithmTrace.model_validate(trace_data),
        evidence_grounded=evidence_grounded,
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
    Retrieve logged farmer interactions for dataset inspection and research evaluation.

    All filter parameters are optional and combinable. Results are ordered newest
    first with a stable tie-breaker. Pagination metadata (total, limit, offset) is
    always included in the response.
    """
    records = dataset_service.list_interactions(
        limit=limit,
        offset=offset,
        crop=crop,
        intent=intent,
        evidence_grounded=evidence_grounded,
    )
    total = dataset_service.count_interactions(
        crop=crop,
        intent=intent,
        evidence_grounded=evidence_grounded,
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
