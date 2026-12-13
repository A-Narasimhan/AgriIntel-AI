import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.core.config import settings
from app.core.schemas import RetrievedChunk
from app.services.llm_service import GroqUnavailableError, LLMService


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

    async def handler(request):
        assert request.headers["Authorization"] == "Bearer test-only-key"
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
