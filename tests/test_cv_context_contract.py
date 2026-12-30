"""Unit tests for the guarded CV handoff contract and advisory trace counts."""

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.api.advisory import _resolve_cv_hints
from app.core.schemas import (
    AdvisoryRequest,
    CVContext,
    RetrievedChunk,
    SourceReference,
)
from app.main import app
from app.services.dataset_service import dataset_service
from app.services.llm_service import LLMService
from app.services.retrieval_service import retrieval_service


def _soybean_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="soybean_p52_c0",
        text=(
            "YMD caused by Mungbean Yellow Mosaic India Virus (MYMIV) produces "
            "yellow mosaic symptoms on soybean leaves."
        ),
        source="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
        title="ICAR-IISR Extension Bulletin 18",
        crop="soybean",
        page=52,
        year=2023,
    )


def test_cv_hints_ignored_when_fallback_to_text_is_true():
    request = AdvisoryRequest(
        query="What symptoms appear on the leaves?",
        cv_context=CVContext(
            crop="soybean",
            growth_stage="vegetative",
            detected_issue="yellow mosaic",
            intent="disease",
            confidence=0.95,
            fallback_to_text=True,
        ),
    )

    crop, stage = _resolve_cv_hints(request)
    assert crop is None
    assert stage is None


def test_cv_hints_ignored_when_confidence_below_threshold():
    request = AdvisoryRequest(
        query="What symptoms appear on the leaves?",
        cv_context=CVContext(
            crop="soybean",
            growth_stage="flowering",
            confidence=0.35,
            fallback_to_text=False,
        ),
    )

    crop, stage = _resolve_cv_hints(request)
    assert crop is None
    assert stage is None


def test_explicit_request_fields_override_high_confidence_cv_hints():
    request = AdvisoryRequest(
        query="How to manage blast disease?",
        crop="rice",
        crop_stage="tillering",
        cv_context=CVContext(
            crop="cotton",
            growth_stage="boll formation",
            confidence=0.92,
            fallback_to_text=False,
        ),
    )

    crop, stage = _resolve_cv_hints(request)
    assert crop == "rice"
    assert stage == "tillering"


def test_high_confidence_cv_hint_populates_missing_crop_safely():
    request = AdvisoryRequest(
        query="What are the yellow mosaic virus symptoms?",
        cv_context=CVContext(
            crop="soybean",
            growth_stage="vegetative",
            confidence=0.92,
            fallback_to_text=False,
        ),
    )

    crop, stage = _resolve_cv_hints(request)
    assert crop == "soybean"
    assert stage == "vegetative"


def test_advisory_endpoint_uses_cv_crop_hint_and_returns_trace_rejection_counts():
    client = TestClient(app)
    fake_source = SourceReference(
        source_id="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
        title="ICAR-IISR Extension Bulletin 18",
        crop="soybean",
        page=52,
        excerpt="YMD caused by Mungbean Yellow Mosaic India Virus (MYMIV).",
    )

    with (
        patch.object(retrieval_service, "retrieve", return_value=[_soybean_chunk()]),
        patch(
            "app.api.advisory.llm_service.generate_advisory",
            new=AsyncMock(
                return_value=("Soybean YMV advisory.", [fake_source], True)
            ),
        ),
        patch(
            "app.api.advisory.llm_service.intent_coverage",
            return_value=(["disease"], []),
        ),
        patch(
            "app.api.advisory.llm_service.build_actionable_recommendations",
            return_value=[],
        ),
        patch.object(dataset_service, "log_interaction", return_value=None),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "What are the yellow mosaic virus symptoms?",
                "cv_context": {
                    "crop": "soybean",
                    "growth_stage": "vegetative",
                    "confidence": 0.92,
                    "fallback_to_text": False,
                },
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "soybean"
    assert data["crop_stage"] == "vegetative"
    gen_trace = data["retrieval_trace"]["advisory_generation"]
    assert isinstance(gen_trace["rejected_claims_count"], int)
    assert isinstance(gen_trace["citation_rejections_count"], int)
    assert gen_trace["rejected_claims_count"] == 0
    assert gen_trace["citation_rejections_count"] == 0


def test_llm_service_records_integer_rejection_counts_on_ungrounded_provider_output():
    import asyncio
    from app.core.config import settings

    service = LLMService()
    original_provider = settings.llm_provider
    original_key = settings.groq_api_key
    settings.llm_provider = "groq"
    settings.groq_api_key = "test-key"
    trace = {}
    try:
        with patch.object(
            service,
            "_call_groq",
            new=AsyncMock(
                return_value=(
                    "Apply imaginary pesticide X at 99 ml/L tomorrow. "
                    "[Source: missing.pdf, Page 999]"
                )
            ),
        ):
            asyncio.run(
                service.generate_advisory(
                    query="How to identify yellow mosaic virus symptoms in soybean?",
                    crop="soybean",
                    location=None,
                    weather=None,
                    chunks=[_soybean_chunk()],
                    crop_stage="vegetative",
                    intent="disease",
                    intents=["disease"],
                    trace=trace,
                )
            )
    finally:
        settings.llm_provider = original_provider
        settings.groq_api_key = original_key

    gen_trace = trace["advisory_generation"]
    assert isinstance(gen_trace["rejected_claims_count"], int)
    assert isinstance(gen_trace["citation_rejections_count"], int)
    assert gen_trace["rejected_claims_count"] >= 1
    assert gen_trace["citation_rejections_count"] >= 1
