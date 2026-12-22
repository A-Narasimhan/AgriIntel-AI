"""
Pydantic schemas defining data contracts for AgriIntel AI API.
"""

from typing import List, Optional, Any, Dict, Literal
from pydantic import BaseModel, Field


# ---------------------------------------------------------
# System & Health
# ---------------------------------------------------------

class HealthResponse(BaseModel):
    """Shape of the response returned by GET /health."""
    status: str = Field(..., description="Current status of the service, e.g. 'ok'.")
    app_name: str = Field(..., description="Name of the application.")
    version: str = Field(..., description="Current application version.")
    environment: str = Field(..., description="Environment the app is running in.")


# ---------------------------------------------------------
# Retrieval
# ---------------------------------------------------------

class RetrievalRequest(BaseModel):
    """Request model for knowledge retrieval."""
    query: str = Field(..., min_length=2, description="Farmer or researcher query.")
    crop: Optional[str] = Field(None, description="Target crop (rice, cotton, maize, groundnut, soybean).")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of chunks to retrieve.")
    location: Optional[str] = Field(None, description="Optional location for regional relevance ranking.")


class RetrievedChunk(BaseModel):
    """A single retrieved evidence chunk with provenance metadata."""
    text: str = Field(..., description="Chunk content.")
    source: str = Field(..., description="Filename or source document identifier.")
    title: str = Field(..., description="Document or section title.")
    crop: str = Field(..., description="Target crop.")
    page: Optional[int] = Field(None, description="Original document page number.")
    year: Optional[int] = Field(None, description="Publication year.")
    topic: Optional[str] = Field(None, description="Agricultural domain/topic.")
    score: Optional[float] = Field(None, description="Relevance score (higher is more similar).")
    distance: Optional[float] = Field(None, description="Raw Chroma distance; not a probability.")
    chunk_id: Optional[str] = Field(None, description="Stable vector-store chunk identifier.")
    rerank_score: Optional[float] = Field(None, description="Optional cross-encoder score.")
    fusion_score: Optional[float] = Field(None, description="Hybrid reciprocal-rank fusion score.")
    regional_scope: Optional[str] = Field(None, description="Regional scope inferred from passage text.")


class RetrievalResponse(BaseModel):
    """Response containing retrieved agricultural evidence."""
    query: str
    crop: Optional[str] = None
    results: List[RetrievedChunk]
    total_found: int


# ---------------------------------------------------------
# Weather
# ---------------------------------------------------------

class WeatherContext(BaseModel):
    """Structured weather information for agricultural context."""
    location: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    temperature: Optional[float] = Field(None, description="Current temperature in Celsius.")
    humidity: Optional[float] = Field(None, description="Relative humidity percentage.")
    precipitation: Optional[float] = Field(None, description="Current precipitation in mm.")
    wind_speed: Optional[float] = Field(None, description="Wind speed in km/h.")
    condition: Optional[str] = Field(None, description="Human-readable weather description.")
    forecast_summary: Optional[str] = Field(None, description="Brief 3-day forecast summary.")
    is_available: bool = Field(default=True, description="Whether live weather was successfully retrieved.")
    note: Optional[str] = Field(None, description="Fallback or status message.")


# ---------------------------------------------------------
# Advisory
# ---------------------------------------------------------

class AdvisoryRequest(BaseModel):
    """Farmer request for agricultural advisory."""
    query: str = Field(..., min_length=2, description="Farmer's query.")
    crop: Optional[str] = Field(None, description="Crop name. If omitted, will be inferred from query.")
    location: Optional[str] = Field(None, description="Location (e.g. Warangal, Hyderabad, Guntur).")
    crop_stage: Optional[str] = Field(None, description="Optional crop growth stage (e.g. vegetative, flowering, boll formation).")


class SourceReference(BaseModel):
    """Attribution citation for grounded evidence."""
    source_id: Optional[str] = None
    title: str
    crop: str
    institution: Optional[str] = None
    source_url: Optional[str] = None
    page: Optional[int] = None
    year: Optional[int] = None
    excerpt: Optional[str] = None
    regional_scope: Optional[str] = None


class ActionableRecommendation(BaseModel):
    """One recommendation traced to an independently validated evidence excerpt."""
    priority: Literal["immediate", "preventive", "monitoring", "planned"] = "planned"
    action: str
    explanation: Optional[str] = None
    timing_or_conditions: Optional[str] = None
    supporting_evidence: Optional[SourceReference] = None


class RetrievalTraceCandidate(BaseModel):
    """A candidate and its observed score/rank at one retrieval stage."""
    rank: Optional[int] = None
    final_rank: Optional[int] = None
    chunk_id: Optional[str] = None
    source: Optional[str] = None
    title: Optional[str] = None
    crop: Optional[str] = None
    page: Optional[int] = None
    text: Optional[str] = None
    score: Optional[float] = None
    score_kind: Optional[str] = None
    fusion_score: Optional[float] = None
    rerank_score: Optional[float] = None
    retrieval_pass: Optional[str] = None


class RetrievalTraceDecision(BaseModel):
    """Observed decision for a candidate at a retrieval or validation stage."""
    stage: str
    outcome: Literal["retained", "rejected", "not_applied"]
    reason: str
    chunk_id: Optional[str] = None
    source: Optional[str] = None
    page: Optional[int] = None
    crop_metadata: Optional[str] = None
    intent: Optional[str] = None


class RetrievalTraceRun(BaseModel):
    """One actual semantic/lexical retrieval run for a requested intent."""
    intent: Optional[str] = None
    query_variant: Optional[str] = None
    retrieval_mode: str
    metadata_filter: Dict[str, Any] = Field(default_factory=dict)
    semantic_candidates: List[RetrievalTraceCandidate] = Field(default_factory=list)
    lexical_candidates: List[RetrievalTraceCandidate] = Field(default_factory=list)
    fusion_candidates: List[RetrievalTraceCandidate] = Field(default_factory=list)
    filter_decisions: List[RetrievalTraceDecision] = Field(default_factory=list)
    final_candidates: List[RetrievalTraceCandidate] = Field(default_factory=list)
    rrf_k: Optional[int] = None


class EvidenceValidationTrace(BaseModel):
    """Intent-level evidence validation decisions for retrieved candidates."""
    status: Literal["supported", "partial", "insufficient"] = "insufficient"
    supported_intents: List[str] = Field(default_factory=list)
    unsupported_intents: List[str] = Field(default_factory=list)
    decisions: List[RetrievalTraceDecision] = Field(default_factory=list)
    final_evidence: List[RetrievalTraceCandidate] = Field(default_factory=list)


class AdvisoryGenerationTrace(BaseModel):
    """Safe, non-sensitive summary of the advisory-generation path."""
    configured_provider: Optional[str] = None
    method: Optional[str] = None
    fallback_reason: Optional[str] = None


class RetrievalAlgorithmTrace(BaseModel):
    """Structured, user-visible trace of one advisory retrieval pipeline."""
    query: str
    crop: Optional[str] = None
    intent: Optional[str] = None
    crop_stage: Optional[str] = None
    location: Optional[str] = None
    disease_terms: List[str] = Field(default_factory=list)
    pest_terms: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    retrieval_runs: List[RetrievalTraceRun] = Field(default_factory=list)
    evidence_validation: EvidenceValidationTrace = Field(
        default_factory=EvidenceValidationTrace
    )
    advisory_generation: AdvisoryGenerationTrace = Field(
        default_factory=AdvisoryGenerationTrace
    )


class AdvisoryResponse(BaseModel):
    """Grounded agricultural advisory response with citations and weather."""
    interaction_id: str
    timestamp: str
    query: str
    crop: str
    location: Optional[str] = None
    intent: str
    intents: List[str] = Field(
        default_factory=list,
        description="All detected advisory intents; intent remains the primary intent for compatibility.",
    )
    supported_intents: List[str] = Field(
        default_factory=list,
        description="Detected intents with locally applicable validated evidence.",
    )
    unsupported_intents: List[str] = Field(
        default_factory=list,
        description="Detected intents without locally applicable validated evidence.",
    )
    evidence_status: Literal["supported", "partial", "insufficient"] = Field(
        default="insufficient",
        description="Evidence coverage status: supported, partial, or insufficient.",
    )
    advisory_state: Literal[
        "evidence_supported",
        "limited_evidence_precaution",
        "no_safe_recommendation",
    ] = Field(
        default="no_safe_recommendation",
        description=(
            "User-facing advisory state distinguishing supported evidence, "
            "limited evidence with general precautions, and no safe recommendation."
        ),
    )
    crop_stage: Optional[str] = None
    weather: Optional[WeatherContext] = None
    advisory: str
    recommendations: List[ActionableRecommendation] = Field(
        default_factory=list,
        description="Individually validated actionable excerpts with provenance.",
    )
    sources: List[SourceReference]
    retrieval_trace: Optional[RetrievalAlgorithmTrace] = Field(
        default=None,
        description="Execution trace for query understanding, retrieval, and evidence validation.",
    )
    evidence_grounded: bool = Field(
        ...,
        description=(
            "True only when every requested intent has locally applicable evidence; "
            "False when the advisory has partial or no intent coverage."
        ),
    )


# ---------------------------------------------------------
# Interaction Dataset & Persistence
# ---------------------------------------------------------

class InteractionRecord(BaseModel):
    """Record representing a logged farmer interaction."""
    interaction_id: str
    timestamp: str
    query: str
    crop: str
    location: Optional[str] = None
    intent: Optional[str] = None
    crop_stage: Optional[str] = None
    weather_summary: Optional[str] = None
    advisory: str
    evidence_grounded: bool
    source_count: int
    citations: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Parsed source citations from raw_sources_json; empty list if not available.",
    )


class InteractionListResponse(BaseModel):
    """Paginated list of recorded farmer interactions for dataset analysis."""
    total: int
    limit: int
    offset: int
    interactions: List[InteractionRecord]
