"""
Agricultural knowledge retrieval API routes.
"""

from typing import List
import time

from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.core.schemas import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievalTraceRequest,
    RetrievalTraceResponse,
    RetrievedChunk,
    TraceCandidate,
    TraceEvidenceValidation,
    TraceFilters,
    TraceRejectedChunk,
)
from app.rag.evidence import validate_evidence
from app.services.query_service import query_service
from app.services.retrieval_service import retrieval_service
from app.services.query_service import query_service

router = APIRouter(prefix="/retrieve", tags=["Knowledge Retrieval"])


def _to_trace_candidates(chunks: List[RetrievedChunk]) -> List[TraceCandidate]:
    """Convert ranked RetrievedChunk objects into trace entries preserving citations."""
    candidates: List[TraceCandidate] = []
    for rank, chunk in enumerate(chunks, start=1):
        text = (chunk.text or "").replace("\n", " ").strip()
        preview = text[:200] + "..." if len(text) > 200 else text
        candidates.append(
            TraceCandidate(
                rank=rank,
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                title=chunk.title,
                crop=chunk.crop,
                page=chunk.page,
                year=chunk.year,
                topic=chunk.topic,
                score=chunk.score,
                text_preview=preview,
            )
        )
    return candidates


@router.post("", response_model=RetrievalResponse)
def retrieve_knowledge(request: RetrievalRequest) -> RetrievalResponse:
    """
    Retrieve domain-specific agricultural evidence chunks from ChromaDB.
    Supports filtering by crop (rice, cotton, maize, groundnut, soybean).
    """
    try:
        detected_crop, intent, growth_stage = query_service.extract_context(
            query=request.query,
            explicit_crop=request.crop,
        )
        detected_intents = query_service.extract_intents(request.query)
        results = retrieval_service.retrieve(
            query=request.query,
            crop=request.crop or detected_crop,
            top_k=request.top_k,
            intent=intent,
            intents=detected_intents,
            growth_stage=growth_stage,
            location=request.location,
        )
        return RetrievalResponse(
            query=request.query,
            crop=request.crop,
            results=results,
            total_found=len(results),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {str(e)}")


@router.post("/trace", response_model=RetrievalTraceResponse)
def trace_retrieval(request: RetrievalTraceRequest) -> RetrievalTraceResponse:
    """
    Expose real end-to-end retrieval pipeline trace for debugging and auditing:
    - Detected crop, intent, and growth stage
    - Applied crop/section/intent filters
    - Semantic, BM25, and RRF ranked candidates with scores
    - Evidence validation accepted/rejected chunks and reasons

    Disabled (HTTP 403) when settings.debug is False.
    """
    if not settings.debug:
        raise HTTPException(
            status_code=403,
            detail="Retrieval trace endpoint is disabled when DEBUG=False.",
        )

    try:
        detected_crop, intent, detected_stage = query_service.extract_context(
            query=request.query,
            explicit_crop=request.crop,
            explicit_stage=request.crop_stage,
        )

        trace = retrieval_service.retrieve_with_trace(
            query=request.query,
            crop=detected_crop,
            top_k=request.top_k,
            mode=request.mode,
            rrf_k=request.rrf_k,
        )

        t_val = time.perf_counter()
        if detected_crop:
            validation = validate_evidence(
                chunks=trace["results"],
                query=request.query,
                crop=detected_crop,
                intent=intent,
                crop_stage=detected_stage,
            )
            ev_trace = TraceEvidenceValidation(
                is_valid=validation.is_valid,
                reason=validation.reason,
                accepted_count=len(validation.valid_chunks),
                rejected_count=len(validation.rejected_chunks),
                accepted_chunks=_to_trace_candidates(validation.valid_chunks),
                rejected_chunks=[
                    TraceRejectedChunk(
                        chunk_id=r.get("chunk_id"),
                        source=r.get("source", "unknown"),
                        page=r.get("page"),
                        crop=r.get("crop", "unknown"),
                        reasons=r.get("reasons", []),
                    )
                    for r in validation.rejected_chunks
                ],
                checks=validation.checks,
            )
        else:
            ev_trace = TraceEvidenceValidation(
                is_valid=False,
                reason="Target crop could not be identified; evidence validation skipped.",
                accepted_count=0,
                rejected_count=len(trace["results"]),
                accepted_chunks=[],
                rejected_chunks=[
                    TraceRejectedChunk(
                        chunk_id=c.chunk_id,
                        source=c.source,
                        page=c.page,
                        crop=c.crop,
                        reasons=["target_crop_unidentified"],
                    )
                    for c in trace["results"]
                ],
                checks={"target_crop": None, "intent": intent},
            )
        timings = dict(trace["timings_ms"])
        timings["validation_ms"] = round((time.perf_counter() - t_val) * 1000.0, 2)

        return RetrievalTraceResponse(
            query=request.query,
            detected_crop=detected_crop,
            intent=intent,
            crop_stage=detected_stage,
            mode=trace["mode"],
            rrf_k=trace["rrf_k"],
            candidate_k=trace["candidate_k"],
            top_k=trace["top_k"],
            filters=TraceFilters(
                crop_filter=trace["normalized_crop"],
                crop_filter_applied=trace["crop_filter_applied"],
                section_filter=None,
                section_filter_applied=False,
                intent_filter=intent,
                intent_filter_stage="evidence_validation",
                growth_stage=detected_stage,
            ),
            semantic_candidates=_to_trace_candidates(trace["semantic_results"]),
            bm25_candidates=_to_trace_candidates(trace["bm25_results"]),
            rrf_results=_to_trace_candidates(trace["results"]),
            evidence_validation=ev_trace,
            timings_ms=timings,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval trace error: {str(e)}")
