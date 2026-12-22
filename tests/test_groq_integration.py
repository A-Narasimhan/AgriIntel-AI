import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.core.config import settings
from app.core.schemas import RetrievedChunk
from app.services.llm_service import (
    GroqUnavailableError,
    LLMProviderUnavailableError,
    LLMService,
)


def _chunk(crop: str) -> RetrievedChunk:
    return RetrievedChunk(
        text=f"Crop cultivation guidance for {crop}: Prepare the field and follow locally applicable crop-management practices.",
        source=f"{crop}_source.pdf",
        title=f"{crop.capitalize()} Source",
        crop=crop,
        page=1,
        chunk_id=f"{crop}_groq_test",
    )


def test_groq_success_returns_content(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")
    monkeypatch.setattr(settings, "groq_model", "openai/gpt-oss-120b")

    async def handler(request):
        assert request.headers["Authorization"] == "Bearer test-only-key"
        assert str(request.url) == (
            "https://api.groq.com/openai/v1/chat/completions"
        )
        payload = json.loads(request.content)
        assert payload == {
            "model": "openai/gpt-oss-120b",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "user"},
            ],
            "temperature": 0.2,
            "max_tokens": 1000,
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Evidence-grounded advisory"}}]},
            request=request,
        )

    real_async_client = httpx.AsyncClient

    async def run():
        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            lambda timeout=None: real_async_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
            ),
        ):
            return await LLMService()._call_groq("system", "user")

    assert asyncio.run(run()) == "Evidence-grounded advisory"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not-json"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]}),
    ],
)
def test_groq_malformed_or_empty_responses_raise_fallback_error(
    response, monkeypatch
):
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")

    async def handler(request):
        return httpx.Response(
            response.status_code,
            content=response.content,
            headers=response.headers,
            request=request,
        )

    real_async_client = httpx.AsyncClient

    async def run():
        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            lambda timeout=None: real_async_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
            ),
        ):
            await LLMService()._call_groq("system", "user")

    with pytest.raises(GroqUnavailableError, match="invalid response|empty response"):
        asyncio.run(run())


def test_groq_missing_api_key_is_provider_unavailable(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", None)

    with pytest.raises(GroqUnavailableError, match="GROQ_API_KEY is not configured"):
        asyncio.run(LLMService()._call_groq("system", "user"))


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (401, "authentication failed"),
        (403, "authentication failed"),
        (404, "status 404"),
        (429, "quota or rate limit exceeded"),
        (500, "status 500"),
    ],
)
def test_groq_http_errors_raise_fallback_error(status_code, expected, monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")

    async def handler(request):
        return httpx.Response(status_code, text="provider error", request=request)

    real_async_client = httpx.AsyncClient

    async def run():
        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            lambda timeout=None: real_async_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
            ),
        ):
            await LLMService()._call_groq("system", "user")

    with pytest.raises(GroqUnavailableError, match=expected):
        asyncio.run(run())


def test_groq_rate_limit_preserves_safe_headers_and_does_not_retry(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")
    request_count = 0

    async def handler(request):
        nonlocal request_count
        request_count += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": "rate_limit_exceeded",
                    "type": "tokens",
                    "message": "Token limit reached; try again in 4 seconds.",
                }
            },
            headers={
                "retry-after": "4",
                "x-ratelimit-limit-requests": "100",
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-reset-requests": "1m",
                "authorization": "must-not-be-recorded",
            },
            request=request,
        )

    real_async_client = httpx.AsyncClient

    async def run():
        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            lambda timeout=None: real_async_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
            ),
        ):
            await LLMService()._call_groq("system", "user")

    with pytest.raises(GroqUnavailableError) as error:
        asyncio.run(run())

    assert request_count == 1
    assert error.value.status_code == 429
    assert error.value.response_headers == {
        "retry-after": "4",
        "x-ratelimit-limit-requests": "100",
        "x-ratelimit-remaining-requests": "0",
        "x-ratelimit-reset-requests": "1m",
    }
    assert error.value.response_error == {
        "code": "rate_limit_exceeded",
        "type": "tokens",
        "message": "Token limit reached; try again in 4 seconds.",
    }


def test_groq_timeout_raises_fallback_error(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")

    async def handler(request):
        raise httpx.TimeoutException("timed out", request=request)

    real_async_client = httpx.AsyncClient

    async def run():
        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            lambda timeout=None: real_async_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
            ),
        ):
            await LLMService()._call_groq("system", "user")

    with pytest.raises(GroqUnavailableError, match="timed out"):
        asyncio.run(run())


@pytest.mark.parametrize(
    ("provider", "key_setting", "method_name", "response_body"),
    [
        (
            "gemini",
            "gemini_api_key",
            "_call_gemini",
            {"candidates": [{"content": {"parts": [{"text": "Validated excerpt"}]}}]},
        ),
        (
            "openai",
            "openai_api_key",
            "_call_openai",
            {"choices": [{"message": {"content": "Validated excerpt"}}]},
        ),
    ],
)
def test_gemini_and_openai_adapters_return_successful_content(
    provider, key_setting, method_name, response_body, monkeypatch
):
    monkeypatch.setattr(settings, key_setting, "test-only-key")
    if provider == "openai":
        monkeypatch.setattr(settings, "openai_base_url", "https://provider.test/v1")

    async def handler(request):
        if provider == "gemini":
            assert request.url.params["key"] == "test-only-key"
        else:
            assert request.headers["Authorization"] == "Bearer test-only-key"
            assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json=response_body, request=request)

    real_async_client = httpx.AsyncClient

    async def run():
        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            lambda timeout=None: real_async_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
            ),
        ):
            return await getattr(LLMService(), method_name)("system", "user")

    assert asyncio.run(run()) == "Validated excerpt"


@pytest.mark.parametrize(
    ("provider", "key_setting", "method_name"),
    [
        ("gemini", "gemini_api_key", "_call_gemini"),
        ("openai", "openai_api_key", "_call_openai"),
    ],
)
def test_gemini_and_openai_adapter_failures_are_normalized(
    provider, key_setting, method_name, monkeypatch
):
    monkeypatch.setattr(settings, key_setting, "test-only-key")

    async def handler(request):
        return httpx.Response(503, text="provider error", request=request)

    real_async_client = httpx.AsyncClient

    async def run():
        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            lambda timeout=None: real_async_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
            ),
        ):
            await getattr(LLMService(), method_name)("system", "user")

    with pytest.raises(LLMProviderUnavailableError):
        asyncio.run(run())


def test_ollama_adapter_returns_content_from_native_chat_api(monkeypatch):
    monkeypatch.setattr(settings, "ollama_base_url", "http://ollama.test")
    monkeypatch.setattr(settings, "ollama_model", "test-model")

    async def handler(request):
        assert request.url.path == "/api/chat"
        body = request.read()
        assert b'"model":"test-model"' in body
        assert b'"stream":false' in body
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "Validated excerpt"}},
            request=request,
        )

    real_async_client = httpx.AsyncClient

    async def run():
        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            lambda timeout=None: real_async_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
            ),
        ):
            return await LLMService()._call_ollama("system", "user")

    assert asyncio.run(run()) == "Validated excerpt"


def test_ollama_adapter_failure_is_normalized(monkeypatch):
    monkeypatch.setattr(settings, "ollama_base_url", "http://ollama.test")

    async def handler(request):
        return httpx.Response(503, text="provider error", request=request)

    real_async_client = httpx.AsyncClient

    async def run():
        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            lambda timeout=None: real_async_client(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
            ),
        ):
            await LLMService()._call_ollama("system", "user")

    with pytest.raises(LLMProviderUnavailableError):
        asyncio.run(run())


@pytest.mark.parametrize(
    ("provider", "key_setting", "method_name"),
    [
        ("gemini", "gemini_api_key", "_call_gemini"),
        ("openai", "openai_api_key", "_call_openai"),
        ("groq", "groq_api_key", "_call_groq"),
        ("ollama", None, "_call_ollama"),
    ],
)
def test_provider_output_must_match_validated_evidence(
    provider, key_setting, method_name, monkeypatch
):
    monkeypatch.setattr(settings, "llm_provider", provider)
    if key_setting:
        monkeypatch.setattr(settings, key_setting, "test-only-key")
    evidence = _chunk("groundnut").model_copy(update={
        "text": "Recommended sowing method for groundnut: sow in rows at 30 cm spacing."
    })
    service = LLMService()
    setattr(
        service,
        method_name,
        AsyncMock(return_value="Apply fertilizer every week for better growth."),
    )

    advisory, _, grounded = asyncio.run(
        service.generate_advisory(
            query="What is the recommended sowing method for groundnut?",
            crop="groundnut",
            location=None,
            weather=None,
            chunks=[evidence],
            intent="cultivation",
            intents=["cultivation"],
        )
    )

    assert grounded is True
    assert "Apply fertilizer every week" not in advisory
    assert "Recommended sowing method for groundnut" in advisory


@pytest.mark.parametrize(
    ("provider", "key_setting", "method_name"),
    [
        ("gemini", "gemini_api_key", "_call_gemini"),
        ("openai", "openai_api_key", "_call_openai"),
        ("groq", "groq_api_key", "_call_groq"),
        ("ollama", None, "_call_ollama"),
    ],
)
def test_provider_may_return_a_verbatim_validated_excerpt(
    provider, key_setting, method_name, monkeypatch
):
    monkeypatch.setattr(settings, "llm_provider", provider)
    if key_setting:
        monkeypatch.setattr(settings, key_setting, "test-only-key")
    evidence_sentence = (
        "Recommended sowing method for groundnut: sow in rows at 30 cm spacing."
    )
    evidence = _chunk("groundnut").model_copy(update={"text": evidence_sentence})
    service = LLMService()
    setattr(service, method_name, AsyncMock(return_value=evidence_sentence))

    advisory, _, grounded = asyncio.run(
        service.generate_advisory(
            query="What is the recommended sowing method for groundnut?",
            crop="groundnut",
            location=None,
            weather=None,
            chunks=[evidence],
            intent="cultivation",
            intents=["cultivation"],
        )
    )

    assert grounded is True
    assert advisory == evidence_sentence


def test_groq_prompt_contains_only_validated_sentences_from_candidate_chunks(
    monkeypatch,
):
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")
    evidence_sentence = (
        "Recommended sowing method for groundnut: sow in rows at 30 cm spacing."
    )
    chunk = _chunk("groundnut").model_copy(update={
        "text": (
            evidence_sentence
            + " Apply pesticide at 10 ml/L every week."
        )
    })
    captured_prompts = {}

    async def groq_response(system_prompt, user_prompt):
        captured_prompts["system"] = system_prompt
        captured_prompts["user"] = user_prompt
        return evidence_sentence

    service = LLMService()
    service._call_groq = AsyncMock(side_effect=groq_response)

    advisory, _, grounded = asyncio.run(
        service.generate_advisory(
            query="What is the recommended sowing method for groundnut?",
            crop="groundnut",
            location=None,
            weather=None,
            chunks=[chunk],
            intent="cultivation",
            intents=["cultivation"],
        )
    )

    assert grounded is True
    assert advisory == evidence_sentence
    assert evidence_sentence in captured_prompts["user"]
    assert (
        "[Source 1: Groundnut Source (groundnut_source.pdf), Page 1, "
        "Crop: Groundnut, Regional scope: general]"
        in captured_prompts["user"]
    )
    assert "Apply pesticide at 10 ml/L" not in captured_prompts["user"]
    assert "Put each citation on the same line as the claim" in captured_prompts[
        "system"
    ]


def test_provider_independent_claims_match_separate_evidence_excerpts():
    assert LLMService._provider_response_is_grounded(
        "Monitor aphids and spray pesticide.",
        ["Monitor aphids.", "Spray pesticide."],
    )


def test_provider_grounding_accepts_conservative_paraphrase():
    evidence = (
        "Harvest when 80-85% of grains on each panicle turn golden yellow."
    )
    paraphrase = (
        "Harvest when grains on each panicle turn 80-85% golden yellow."
    )

    diagnostics = LLMService._provider_response_diagnostics(
        paraphrase, [evidence]
    )

    assert diagnostics["accepted"] is True
    assert diagnostics["claims"][0]["matched_evidence"] == evidence


def test_provider_grounding_accepts_supported_agricultural_terminology():
    evidence = (
        "Select resistant cotton varieties for cultivation during flowering."
    )
    paraphrase = (
        "Select resistant cotton cultivars for cultivation during bloom."
    )

    diagnostics = LLMService._provider_response_diagnostics(
        paraphrase,
        [{"text": evidence, "crop": "cotton", "source_id": "cotton.pdf", "page": 2}],
    )

    assert diagnostics["accepted"] is True
    assert diagnostics["claims"][0]["matched_evidence"] == evidence


def test_provider_grounding_associates_immediately_following_citation_line():
    evidence = (
        "Foliar sprays of 2% urea (flowering) and 2% DAP (boll stage) are advised."
    )
    source = {
        "source_id": "cotton_production_and_protection.pdf",
        "title": "Cotton Production and Protection",
        "crop": "cotton",
        "page": 21,
    }
    response = (
        "Foliar spray of 2% urea is recommended at the flowering stage of cotton.\n"
        "[Source: cotton_production_and_protection.pdf, Page 21]"
    )

    diagnostics = LLMService._provider_response_diagnostics(
        response,
        [{"text": evidence, **source}],
        [source],
    )

    assert diagnostics["accepted"] is True
    assert diagnostics["claims"][0]["citations"] == [
        "cotton_production_and_protection.pdf, Page 21"
    ]
    assert diagnostics["citation_rejections"] == []


def test_mocked_groq_accepts_cotton_paraphrase_with_next_line_citation(
    monkeypatch,
):
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")
    response = (
        "Foliar spray of 2% urea is recommended at the flowering stage of cotton.\n"
        "[Source: cotton_production_and_protection.pdf, Page 21]"
    )
    chunk = RetrievedChunk(
        text=(
            "Foliar sprays of 2% urea (flowering) and 2% DAP (boll stage) are advised."
        ),
        source="cotton_production_and_protection.pdf",
        title="Cotton Production and Protection",
        crop="cotton",
        page=21,
        chunk_id="cotton_fertilizer_grounding_test",
    )
    service = LLMService()
    service._call_groq = AsyncMock(return_value=response)
    trace = {}

    advisory, sources, grounded = asyncio.run(
        service.generate_advisory(
            query="What fertilizer is advised for cotton during flowering?",
            crop="cotton",
            location=None,
            weather=None,
            chunks=[chunk],
            intent="nutrient_management",
            intents=["nutrient_management"],
            trace=trace,
        )
    )

    assert grounded is True
    assert advisory == response
    assert trace["advisory_generation"]["method"] == "groq"
    assert sources[0].source_id == "cotton_production_and_protection.pdf"
    assert sources[0].page == 21


def test_mocked_groq_accepts_rice_dry_period_claim_from_validated_sentence(
    monkeypatch,
):
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")
    response = (
        "This is especially important under extended dry periods to avoid "
        "moisture stress. [Source: rice_guide.pdf, Page 24]"
    )
    chunk = RetrievedChunk(
        text=(
            "If irrigation is available, apply water during critical growth "
            "stages: at tillering, flowering, and grain filling. "
            "This is especially important under extended dry periods to avoid "
            "moisture stress."
        ),
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=24,
        chunk_id="rice_dry_period_grounding_test",
    )
    service = LLMService()
    service._call_groq = AsyncMock(return_value=response)
    trace = {}

    advisory, sources, grounded = asyncio.run(
        service.generate_advisory(
            query="How should rice be irrigated during dry periods?",
            crop="rice",
            location=None,
            weather=None,
            chunks=[chunk],
            intent="irrigation",
            intents=["irrigation"],
            trace=trace,
        )
    )

    assert grounded is True
    assert advisory == response
    assert trace["advisory_generation"]["method"] == "groq"
    assert sources[0].source_id == "rice_guide.pdf"
    assert sources[0].page == 24
    assert sources[0].excerpt == (
        "This is especially important under extended dry periods to avoid "
        "moisture stress."
    )


def test_standalone_citation_line_does_not_hide_source_or_page_mismatch():
    evidence = {
        "text": "Apply 20 kg of nitrogen during flowering.",
        "source_id": "rice_guide.pdf",
        "title": "Rice Guide",
        "crop": "rice",
        "page": 7,
    }
    response = (
        "Apply 20 kg of nitrogen during flowering.\n"
        "[Source: wrong_source.pdf, Page 7]"
    )

    diagnostics = LLMService._provider_response_diagnostics(
        response,
        [evidence],
        [{"source_id": "rice_guide.pdf", "title": "Rice Guide", "page": 7}],
    )

    assert diagnostics["accepted"] is False
    assert diagnostics["citation_rejections"] == [{
        "citation": "wrong_source.pdf, Page 7",
        "reason": "source_or_page_not_in_validated_evidence",
    }]


def test_provider_grounding_ignores_only_nonclaim_introductions():
    evidence = "Harvest when grains turn golden yellow."
    response = (
        "Based on the retrieved evidence:\n"
        "Harvest when grains turn golden yellow."
    )

    diagnostics = LLMService._provider_response_diagnostics(
        response, [evidence]
    )

    assert diagnostics["accepted"] is True
    assert [claim["claim"] for claim in diagnostics["claims"]] == [
        "Harvest when grains turn golden yellow."
    ]


def test_provider_grounding_uses_validated_crop_metadata_for_paraphrases():
    evidence = (
        "Foliar sprays of 2% urea (flowering) and 2% DAP (boll stage) are advised."
    )
    source = {
        "source_id": "cotton_production_and_protection.pdf",
        "title": "Cotton Production and Protection",
        "crop": "cotton",
        "page": 21,
    }
    validated_evidence = [{"text": evidence, **source}]

    matching_crop = LLMService._provider_response_diagnostics(
        "Foliar spray of 2% urea is recommended at the flowering stage of cotton.",
        validated_evidence,
        [source],
    )
    conflicting_crop = LLMService._provider_response_diagnostics(
        "Foliar spray of 2% urea is recommended at the flowering stage of maize.",
        validated_evidence,
        [source],
    )
    conflicting_stage = LLMService._provider_response_diagnostics(
        "Foliar spray of 2% urea is recommended at the boll stage of cotton.",
        validated_evidence,
        [source],
    )

    assert matching_crop["accepted"] is True
    assert conflicting_crop["accepted"] is False
    assert conflicting_stage["accepted"] is False
    assert "claim_growth_stage_mismatched_to_product" in (
        conflicting_stage["claims"][0]["rejection_reasons"]
    )


def test_provider_grounding_rejects_application_method_mismatch():
    simple_method_mismatch = LLMService._provider_response_diagnostics(
        "Drench cotton during flowering.",
        ["Spray cotton during flowering."],
    )
    evidence = (
        "Spray ProductX 25 EC at 500 ml/ha during flowering."
    )
    diagnostics = LLMService._provider_response_diagnostics(
        "Drench ProductX 25 EC at 500 ml/ha during flowering.",
        [evidence],
    )

    assert simple_method_mismatch["accepted"] is False
    assert "claim_application_method_mismatch" in (
        simple_method_mismatch["claims"][0]["rejection_reasons"]
    )
    assert diagnostics["accepted"] is False
    assert "claim_application_method_mismatched_to_product" in (
        diagnostics["claims"][0]["rejection_reasons"]
    )


def test_provider_grounding_accepts_unicode_range_and_source_citation():
    evidence = (
        "Harvest when about 80-85% of the grains on each panicle turn "
        "golden yellow."
    )
    paraphrase = (
        "Harvest rice when about 80‑85 % of the grains on each panicle turn "
        "golden yellow.【Source: rice_guide.pdf, Page 86】"
    )

    diagnostics = LLMService._provider_response_diagnostics(
        paraphrase,
        [{
            "text": evidence,
            "source_id": "rice_guide.pdf",
            "title": "Rice Guide",
            "crop": "rice",
            "page": 86,
        }],
        [{
            "source": "rice_guide.pdf",
            "title": "Rice Guide",
            "crop": "rice",
            "page": 86,
        }],
    )

    assert diagnostics["accepted"] is True
    assert diagnostics["citation_rejections"] == []


def test_provider_grounding_rejects_unsupported_claim_terms_and_numeric_changes():
    evidence = "Apply 20 kg of nitrogen during flowering."

    unsupported = LLMService._provider_response_diagnostics(
        "Apply 20 kg of nitrogen during flowering and add zinc weekly.",
        [evidence],
    )
    changed_amount = LLMService._provider_response_diagnostics(
        "Apply 25 kg of nitrogen during flowering.",
        [evidence],
    )

    assert unsupported["accepted"] is False
    assert "claim_contains_terms_not_in_a_single_validated_evidence_passage" in (
        unsupported["claims"][-1]["rejection_reasons"]
    )
    assert "claim_numeric_values_or_units_do_not_match_evidence" in (
        changed_amount["claims"][0]["rejection_reasons"]
    )


def test_provider_grounding_checks_multiple_claims_in_one_sentence():
    evidence = [
        "Monitor aphids in groundnut regularly.",
        "Remove weeds manually in groundnut fields.",
    ]

    diagnostics = LLMService._provider_response_diagnostics(
        "Monitor aphids in groundnut regularly and remove weeds manually "
        "in groundnut fields.",
        evidence,
    )

    assert diagnostics["accepted"] is True
    assert len(diagnostics["claims"]) == 2


def test_provider_grounding_reports_all_evidence_supporting_a_claim():
    evidence = [
        {
            "text": "Select resistant cotton varieties.",
            "source_id": "cotton_a.pdf",
            "crop": "cotton",
            "page": 2,
        },
        {
            "text": "Select resistant cotton cultivars.",
            "source_id": "cotton_b.pdf",
            "crop": "cotton",
            "page": 5,
        },
    ]

    diagnostics = LLMService._provider_response_diagnostics(
        "Select resistant cotton cultivars.", evidence
    )

    assert diagnostics["accepted"] is True
    assert [
        (item["source_id"], item["page"])
        for item in diagnostics["claims"][0]["matched_evidence_passages"]
    ] == [("cotton_a.pdf", 2), ("cotton_b.pdf", 5)]
    assert all(
        check["matched"]
        for check in diagnostics["claims"][0]["evidence_checks"]
    )


def test_provider_grounding_traces_supported_and_unsupported_claims():
    diagnostics = LLMService._provider_response_diagnostics(
        "Monitor aphids in groundnut regularly.\n"
        "Apply 20 kg of nitrogen during flowering.",
        [{
            "text": "Monitor aphids in groundnut regularly.",
            "source_id": "groundnut.pdf",
            "crop": "groundnut",
            "page": 4,
        }],
    )

    assert diagnostics["accepted"] is False
    assert diagnostics["claims"][0]["rejection_reasons"] == []
    assert diagnostics["claims"][1]["rejection_reasons"]
    evidence_check = diagnostics["claims"][1]["evidence_checks"][0]
    assert {
        "source_id": evidence_check["source_id"],
        "page": evidence_check["page"],
        "matched": evidence_check["matched"],
    } == {
        "source_id": "groundnut.pdf",
        "page": 4,
        "matched": False,
    }
    assert evidence_check["rejection_reasons"]
    assert evidence_check["rejection_reasons"] == (
        diagnostics["claims"][1]["rejection_reasons"]
    )


def test_provider_grounding_rejects_source_reference_mismatch():
    valid_reference = LLMService._provider_response_diagnostics(
        "Apply 20 kg of nitrogen during flowering. "
        "[Source: rice_guide.pdf, Page 7]",
        [{
            "text": "Apply 20 kg of nitrogen during flowering.",
            "source_id": "rice_guide.pdf",
            "title": "Rice Guide",
            "crop": "rice",
            "page": 7,
        }],
        [{
            "source": "rice_guide.pdf",
            "title": "Rice Guide",
            "page": 7,
        }],
    )
    diagnostics = LLMService._provider_response_diagnostics(
        "Apply 20 kg of nitrogen during flowering. "
        "[Source: wrong_source.pdf, Page 7]",
        [{
            "text": "Apply 20 kg of nitrogen during flowering.",
            "source_id": "rice_guide.pdf",
            "title": "Rice Guide",
            "crop": "rice",
            "page": 7,
        }],
        [{
            "source": "rice_guide.pdf",
            "title": "Rice Guide",
            "page": 7,
        }],
    )

    assert valid_reference["accepted"] is True
    assert diagnostics["accepted"] is False
    assert diagnostics["citation_rejections"] == [{
        "citation": "wrong_source.pdf, Page 7",
        "reason": "source_or_page_not_in_validated_evidence",
    }]


def test_provider_citation_must_point_to_evidence_supporting_its_claim():
    diagnostics = LLMService._provider_response_diagnostics(
        "Apply 20 kg of nitrogen during flowering. "
        "[Source: wheat_guide.pdf, Page 4]",
        [
            {
                "text": "Apply 20 kg of nitrogen during flowering.",
                "source_id": "rice_guide.pdf",
                "title": "Rice Guide",
                "crop": "rice",
                "page": 7,
            },
            {
                "text": "Monitor aphids regularly in wheat.",
                "source_id": "wheat_guide.pdf",
                "title": "Wheat Guide",
                "crop": "wheat",
                "page": 4,
            },
        ],
        [
            {
                "source_id": "rice_guide.pdf",
                "title": "Rice Guide",
                "crop": "rice",
                "page": 7,
            },
            {
                "source_id": "wheat_guide.pdf",
                "title": "Wheat Guide",
                "crop": "wheat",
                "page": 4,
            },
        ],
    )

    assert diagnostics["accepted"] is False
    assert diagnostics["citation_rejections"] == [{
        "citation": "wheat_guide.pdf, Page 4",
        "reason": "citation_does_not_support_claim",
    }]
    assert diagnostics["claims"][0]["rejection_reasons"] == [
        "claim_citation_mismatch"
    ]


def test_mixed_unsupported_groq_response_uses_grounded_fallback(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")
    chunk = RetrievedChunk(
        text=(
            "Recommended sowing method for groundnut: sow in rows at 30 cm spacing."
        ),
        source="groundnut_source.pdf",
        title="Groundnut Source",
        crop="groundnut",
        page=1,
        chunk_id="groundnut_grounding_fallback_test",
    )
    service = LLMService()
    service._call_groq = AsyncMock(return_value=(
        "Recommended sowing method for groundnut: sow in rows at 30 cm spacing.\n"
        "Apply atrazine at 1 kg/ha every week."
    ))
    trace = {}

    advisory, _, grounded = asyncio.run(
        service.generate_advisory(
            query="What sowing method is recommended for groundnut?",
            crop="groundnut",
            location=None,
            weather=None,
            chunks=[chunk],
            intent="cultivation",
            intents=["cultivation"],
            trace=trace,
        )
    )

    assert grounded is True
    assert "30 cm spacing" in advisory
    assert "atrazine" not in advisory.casefold()
    assert trace["advisory_generation"]["method"] == (
        "offline_grounded_synthesis"
    )
    assert trace["advisory_generation"]["fallback_reason"] == (
        "Provider response contained claims outside validated evidence."
    )


def test_provider_grounding_rejects_omitted_condition_and_negation():
    evidence = "Do not spray cotton during flowering."

    diagnostics = LLMService._provider_response_diagnostics(
        "Spray cotton.", [evidence]
    )

    assert diagnostics["accepted"] is False
    assert "claim_changes_or_omits_evidence_polarity" in (
        diagnostics["claims"][0]["rejection_reasons"]
    )
    assert "claim_omits_a_stage_or_condition_qualifier" in (
        diagnostics["claims"][0]["rejection_reasons"]
    )


@pytest.mark.parametrize(
    ("provider", "key_setting", "method_name"),
    [
        ("gemini", "gemini_api_key", "_call_gemini"),
        ("openai", "openai_api_key", "_call_openai"),
        ("groq", "groq_api_key", "_call_groq"),
        ("ollama", None, "_call_ollama"),
    ],
)
def test_provider_failure_uses_safe_grounded_synthesis(
    provider, key_setting, method_name, monkeypatch
):
    monkeypatch.setattr(settings, "llm_provider", provider)
    if key_setting:
        monkeypatch.setattr(settings, key_setting, "test-only-key")
    evidence = _chunk("groundnut").model_copy(update={
        "text": "Recommended sowing method for groundnut: sow in rows at 30 cm spacing."
    })
    service = LLMService()
    setattr(
        service,
        method_name,
        AsyncMock(
            side_effect=LLMProviderUnavailableError("provider unavailable")
        ),
    )

    advisory, _, grounded = asyncio.run(
        service.generate_advisory(
            query="What is the recommended sowing method for groundnut?",
            crop="groundnut",
            location=None,
            weather=None,
            chunks=[evidence],
            intent="cultivation",
            intents=["cultivation"],
        )
    )

    assert grounded is True
    assert "provider unavailable" not in advisory
    assert "Recommended sowing method for groundnut" in advisory


@pytest.mark.parametrize(
    ("crop", "query", "intent", "text"),
    [
        ("rice", "What fertilizer dose is recommended for rice?", "nutrient_management",
         "Recommended fertilizer application dose for rice is 120 kg nitrogen, 60 kg P2O5 as DAP, and 40 kg potash per hectare."),
        ("cotton", "How to monitor pink bollworm in cotton?", "pest",
         "Monitor cotton pink bollworm infestation regularly and remove damaged bolls as part of crop protection."),
        ("maize", "How to control weeds in maize field?", "weed",
         "Apply atrazine at 1.0 kg/ha as pre-emergence herbicide spray for effective weed management in maize."),
        ("groundnut", "What seed rate is recommended for groundnut?", "cultivation",
         "Use locally applicable groundnut seed rate and spacing recommendations from the registered cultivation guide."),
        ("soybean", "What is the recommended seed rate and spacing for soybean?", "cultivation",
         "Recommended seed rate for soybean is 65-75 kg/ha with row-to-row spacing of 45 cm for optimum plant population."),
    ],
)
def test_groq_failure_falls_back_to_grounded_synthesis(crop, query, intent, text, monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")

    service = LLMService()
    service._call_groq = AsyncMock(side_effect=GroqUnavailableError("Groq unavailable"))

    advisory, sources, grounded = asyncio.run(
        service.generate_advisory(
            query=query,
            crop=crop,
            location=None,
            weather=None,
            chunks=[RetrievedChunk(
                text=text,
                source=f"{crop}_source.pdf",
                title=f"{crop.capitalize()} Source",
                crop=crop,
                page=1,
                chunk_id=f"{crop}_groq_test",
            )],
            intent=intent,
            intents=[intent],
        )
    )

    assert "Agricultural Advisory" in advisory
    assert isinstance(sources, list)
