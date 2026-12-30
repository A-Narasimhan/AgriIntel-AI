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
    chunk_id: Optional[str] = Field(None, description="Unique chunk identifier in the vector store.")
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
# Retrieval Trace (Debug / Audit)
# ---------------------------------------------------------

class RetrievalTraceRequest(BaseModel):
    """Request model for detailed retrieval pipeline tracing."""
    query: str = Field(..., min_length=2, description="Farmer or researcher query.")
    crop: Optional[str] = Field(None, description="Optional explicit crop override.")
    crop_stage: Optional[str] = Field(None, description="Optional explicit crop growth stage override.")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of final fused chunks to return.")
    mode: Optional[str] = Field(None, description="Optional retrieval mode override: semantic, bm25, or hybrid.")
    rrf_k: Optional[int] = Field(None, ge=0, description="Optional RRF k parameter override.")


class TraceCandidate(BaseModel):
    """Ranked candidate chunk emitted by semantic, BM25, or RRF retrieval stage."""
    rank: int
    chunk_id: Optional[str] = None
    source: str
    title: str
    crop: str
    page: Optional[int] = None
    year: Optional[int] = None
    topic: Optional[str] = None
    score: Optional[float] = None
    text_preview: str


class TraceRejectedChunk(BaseModel):
    """Evidence chunk rejected during validation with exact reasons."""
    chunk_id: Optional[str] = None
    source: str
    page: Optional[int] = None
    crop: str
    reasons: List[str]


class TraceFilters(BaseModel):
    """Actual filters applied during retrieval and evidence validation."""
    crop_filter: Optional[str] = None
    crop_filter_applied: bool = False
    section_filter: Optional[str] = None
    section_filter_applied: bool = False
    intent_filter: str = "general"
    intent_filter_stage: str = "evidence_validation"
    growth_stage: Optional[str] = None


class TraceEvidenceValidation(BaseModel):
    """Evidence validation decision summary and chunk-level reasons."""
    is_valid: bool
    reason: str
    accepted_count: int
    rejected_count: int
    accepted_chunks: List[TraceCandidate]
    rejected_chunks: List[TraceRejectedChunk]
    checks: Dict[str, Any] = Field(default_factory=dict)


class RetrievalTraceResponse(BaseModel):
    """Full end-to-end retrieval pipeline trace from real execution."""
    query: str
    detected_crop: Optional[str] = None
    intent: str
    crop_stage: Optional[str] = None
    mode: str
    rrf_k: Optional[int] = None
    candidate_k: int
    top_k: int
    filters: TraceFilters
    semantic_candidates: List[TraceCandidate]
    bm25_candidates: List[TraceCandidate]
    rrf_results: List[TraceCandidate]
    evidence_validation: TraceEvidenceValidation
    timings_ms: Dict[str, float]


# ---------------------------------------------------------
# Weather
# ---------------------------------------------------------

class DailyForecast(BaseModel):
    """Single-day forecast metrics returned by Open-Meteo."""
    date: str
    temp_max: Optional[float] = None
    temp_min: Optional[float] = None
    precipitation_sum: Optional[float] = None
    precipitation_probability_max: Optional[float] = None
    wind_speed_max: Optional[float] = None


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
    forecast_days: List[DailyForecast] = Field(default_factory=list, description="Structured 3-day daily forecast.")
    total_forecast_rain_mm: Optional[float] = Field(None, description="Sum of 3-day forecasted rainfall in mm.")
    max_wind_speed_kmh: Optional[float] = Field(None, description="Peak forecasted wind speed in km/h over 3 days.")
    spray_suitability: Optional[Literal["favorable", "caution_wind", "avoid_rain", "unknown"]] = Field(
        None,
        description="Operational wind/rain suitability assessment for spraying queries.",
    )
    spray_advisory: Optional[str] = Field(
        None,
        description="Wind/rain precaution note when spraying is evaluated.",
    )
    weather_policy: Optional[Literal["included", "skipped_not_relevant", "location_missing", "unavailable"]] = Field(
        None,
        description="Intent-aware weather policy outcome.",
    )
    relevance_reason: Optional[str] = Field(
        None,
        description="Explanation for why weather was included or skipped.",
    )
    disease_diagnosis_disclaimer: Optional[str] = Field(
        None,
        description="Explicit reminder that weather cannot independently diagnose crop diseases.",
    )
    is_available: bool = Field(default=True, description="Whether live weather was successfully retrieved.")
    note: Optional[str] = Field(None, description="Fallback or status message.")


# ---------------------------------------------------------
# Irrigation Decision Support
# ---------------------------------------------------------

IrrigationOutcome = Literal[
    "irrigation_recommended",
    "irrigation_can_be_deferred",
    "additional_information_required",
]


class DecisionRuleResult(BaseModel):
    """Evaluation trace for a single explicit agronomic/weather decision rule."""
    rule_id: str
    label: str
    status: Literal["met", "not_met", "missing"]
    detail: str


class IrrigationDecisionRequest(BaseModel):
    """Request payload for standalone weather-aware irrigation decision support."""
    crop: str = Field(..., min_length=2, description="Target crop (rice, cotton, maize, groundnut, soybean).")
    crop_stage: Optional[str] = Field(None, description="Observed crop growth stage (e.g. flowering, vegetative, tillering).")
    location: Optional[str] = Field(None, description="Farmer location for Open-Meteo weather retrieval.")
    query: Optional[str] = Field(None, description="Optional farmer irrigation question.")
    field_observation: Optional[str] = Field(
        None,
        max_length=500,
        description="Optional manual farmer observation of field conditions (never invented by the system).",
    )


class IrrigationDecisionResponse(BaseModel):
    """Structured evidence-grounded irrigation decision-support outcome."""
    interaction_id: Optional[str] = None
    timestamp: Optional[str] = None
    crop: str
    crop_stage: Optional[str] = None
    location: Optional[str] = None
    outcome: IrrigationOutcome
    outcome_label: str
    reasons: List[str] = Field(default_factory=list)
    explanation: str
    next_steps: List[str] = Field(default_factory=list)
    missing_inputs: List[str] = Field(default_factory=list)
    rules_evaluated: List[DecisionRuleResult] = Field(default_factory=list)
    soil_moisture_notice: str = Field(
        ...,
        description="Explicit statement that soil moisture is not measured or invented without a sensor.",
    )
    field_observation_used: Optional[str] = None
    weather: Optional[WeatherContext] = None
    evidence_grounded: bool = False
    sources: List["SourceReference"] = Field(default_factory=list)


# ---------------------------------------------------------
# Advisory
# ---------------------------------------------------------

class CVContext(BaseModel):
    """Optional CV image-analysis handoff payload (stubbed/guarded contract)."""
    crop: Optional[str] = Field(None, description="Predicted crop label from CV model.")
    growth_stage: Optional[str] = Field(None, description="Predicted crop growth stage.")
    detected_issue: Optional[str] = Field(None, description="Detected pest, disease, or visual symptom.")
    intent: Optional[str] = Field(None, description="Suggested advisory intent derived from image.")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Model confidence score in [0, 1].")
    fallback_to_text: bool = Field(
        default=False,
        description="When True, bypass CV hints and process the request as text-only.",
    )


class AdvisoryRequest(BaseModel):
    """Farmer request for agricultural advisory."""
    query: str = Field(..., min_length=2, description="Farmer's query.")
    crop: Optional[str] = Field(None, description="Crop name. If omitted, will be inferred from query.")
    location: Optional[str] = Field(None, description="Location (e.g. Warangal, Hyderabad, Guntur).")
    crop_stage: Optional[str] = Field(None, description="Optional crop growth stage (e.g. vegetative, flowering, boll formation).")
    cv_context: Optional[CVContext] = Field(
        default=None,
        description="Optional CV payload; ignored safely when absent, low-confidence, or fallback_to_text=True.",
    )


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
    rejected_claims_count: int = 0
    citation_rejections_count: int = 0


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
    weather_included: bool = Field(
        default=False,
        description="True when intent-aware policy fetched weather for this query.",
    )
    weather_policy: Optional[Literal["included", "skipped_not_relevant", "location_missing", "unavailable"]] = Field(
        None,
        description="Outcome of intent-aware weather selection.",
    )
    weather_reason: Optional[str] = Field(
        None,
        description="Reason weather was included or skipped for this query.",
    )
    irrigation_decision: Optional[IrrigationDecisionResponse] = Field(
        None,
        description="Structured irrigation decision support when query intent includes irrigation.",
    )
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
    weather_policy: Optional[str] = None
    irrigation_decision: Optional[Dict[str, Any]] = None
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


# ---------------------------------------------------------
# Farmer Authentication, Profile & Dashboard
# ---------------------------------------------------------

class FarmerRegisterRequest(BaseModel):
    """Registration payload for creating a new farmer account."""
    email: str = Field(..., min_length=5, max_length=254, description="Farmer email address.")
    password: str = Field(..., min_length=8, max_length=128, description="Password (min 8 chars, letter + digit).")
    full_name: str = Field(..., min_length=2, max_length=120, description="Farmer full name.")
    phone: Optional[str] = Field(None, max_length=32, description="Optional contact phone number.")
    location: Optional[str] = Field(None, max_length=120, description="Default town, village, or district.")
    state: Optional[str] = Field(None, max_length=80, description="Optional state or region.")
    preferred_crops: List[str] = Field(default_factory=list, description="Preferred supported crops.")
    farm_size_acres: Optional[float] = Field(None, ge=0, le=100000, description="Optional farm size in acres.")


class FarmerLoginRequest(BaseModel):
    """Login credentials payload."""
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class FarmerProfile(BaseModel):
    """Publicly safe farmer profile (never exposes password hashes or tokens)."""
    farmer_id: str
    email: str
    full_name: str
    phone: Optional[str] = None
    location: Optional[str] = None
    state: Optional[str] = None
    preferred_crops: List[str] = Field(default_factory=list)
    farm_size_acres: Optional[float] = None
    created_at: str
    updated_at: str


class FarmerProfileUpdateRequest(BaseModel):
    """Editable farmer profile fields."""
    full_name: Optional[str] = Field(None, min_length=2, max_length=120)
    phone: Optional[str] = Field(None, max_length=32)
    location: Optional[str] = Field(None, max_length=120)
    state: Optional[str] = Field(None, max_length=80)
    preferred_crops: Optional[List[str]] = None
    farm_size_acres: Optional[float] = Field(None, ge=0, le=100000)


class ChangePasswordRequest(BaseModel):
    """Request payload for authenticated password change."""
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class AuthResponse(BaseModel):
    """Authentication response containing opaque bearer token and safe farmer profile."""
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: str
    farmer: FarmerProfile


class LogoutResponse(BaseModel):
    """Confirmation returned after token revocation."""
    status: str = "logged_out"
    message: str


class FarmerDashboardStats(BaseModel):
    """Aggregated statistics strictly scoped to the authenticated farmer."""
    total_interactions: int
    grounded_interactions: int
    irrigation_decisions_count: int
    crops_queried: Dict[str, int] = Field(default_factory=dict)
    intents_queried: Dict[str, int] = Field(default_factory=dict)
    last_interaction_at: Optional[str] = None


class FarmerDashboardResponse(BaseModel):
    """Farmer dashboard snapshot containing profile, stats, and recent history."""
    farmer: FarmerProfile
    stats: FarmerDashboardStats
    recent_interactions: List[InteractionRecord] = Field(default_factory=list)
    recent_advisories: List[InteractionRecord] = Field(default_factory=list)
