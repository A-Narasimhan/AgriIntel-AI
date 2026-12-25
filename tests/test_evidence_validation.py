"""
Offline regression tests for Phase 4 evidence validation and hybrid integration.

Includes regression cases grounded in real ChromaDB contamination findings:
- Cotton irrigation rejecting Gujarat panicle/grain, summer moong, and legume podding chunks
- Cotton harvesting rejecting Gujarat panicle harvesting and banana/coconut harvesting chunks
- Cross-crop metadata mismatch and non-target-domain rejection
- Intent-specific validation across disease, pest, irrigation, nutrient_management,
  weed, cultivation, and harvesting
- Source filename and page citation preservation (excluding rejected chunks)
- LLMService refusing unsupported recommendations without calling external providers
- Hybrid BM25 + RRF pipeline flowing cleanly into validate_evidence()
"""

import pytest

from app.core.schemas import RetrievedChunk, WeatherContext
from app.rag.evidence import validate_evidence
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService


def _chunk(
    chunk_id: str,
    text: str,
    crop: str = "cotton",
    source: str = "cotton_production_and_protection.pdf",
    page: int = 11,
    year: int = 2025,
    score: float = 0.032,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source=source,
        title="ICAR Kharif Agro-Advisories for Farmers 2025",
        crop=crop,
        page=page,
        year=year,
        topic="crop_management",
        score=score,
    )


def test_cotton_irrigation_rejects_unrelated_crop_chunks_and_keeps_valid_cotton():
    # Mirrors real mis-tagged chunks found in cotton_production_and_protection.pdf during Phase 1 audit
    gujarat_panicle = _chunk(
        "cotton_production_and_protection_p11_c0",
        "Gujarat Stop irrigation 10-12 days before harvesting; harvest when 80-85% grains in the panicle are matured.",
        crop="cotton",
        page=11,
    )
    summer_moong = _chunk(
        "cotton_production_and_protection_p12_c0",
        "ICAR Kharif Agro-Advisory 2025 Summer moong Seed rate and irrigation schedule for medium kernels.",
        crop="cotton",
        page=12,
    )
    legume_podding = _chunk(
        "cotton_production_and_protection_p24_c2",
        "Though drought-tolerant, apply 3 key irrigations during branching, flowering, and podding stages.",
        crop="cotton",
        page=24,
    )
    valid_cotton_irrigation = _chunk(
        "cotton_production_and_protection_p6_c0",
        "Cotton crop under Andhra Pradesh conditions: avoid water stagnation and mitigate moisture stress with drip irrigation.",
        crop="cotton",
        page=6,
    )

    result = validate_evidence(
        chunks=[gujarat_panicle, summer_moong, legume_podding, valid_cotton_irrigation],
        query="What is the recommended irrigation schedule for cotton during dry spells?",
        crop="cotton",
        intent="irrigation",
    )

    assert result.is_valid is True
    assert [c.chunk_id for c in result.valid_chunks] == ["cotton_production_and_protection_p6_c0"]
    assert result.valid_chunks[0].source == "cotton_production_and_protection.pdf"
    assert result.valid_chunks[0].page == 6
    assert len(result.rejected_chunks) == 3
    rejected_ids = {r["chunk_id"] for r in result.rejected_chunks}
    assert rejected_ids == {
        "cotton_production_and_protection_p11_c0",
        "cotton_production_and_protection_p12_c0",
        "cotton_production_and_protection_p24_c2",
    }


def test_cotton_harvesting_rejects_grain_panicle_and_banana_coconut_chunks():
    gujarat_panicle_harvest = _chunk(
        "cotton_p11_c0",
        "Gujarat Stop irrigation 10-12 days before harvesting; harvest when 80-85% grains in the panicle are matured.",
        crop="cotton",
        page=11,
    )
    banana_coconut_harvest = _chunk(
        "cotton_p7_c3",
        "Banana bunch cutter is used to harvest banana bunches. Coconut climbing cycles are used to climb coconut trees.",
        crop="cotton",
        page=7,
    )

    result = validate_evidence(
        chunks=[gujarat_panicle_harvest, banana_coconut_harvest],
        query="When should cotton harvesting and picking be done?",
        crop="cotton",
        intent="harvesting",
    )

    assert result.is_valid is False
    assert result.valid_chunks == []
    assert len(result.rejected_chunks) == 2
    assert all("unrelated_crop_or_domain_content" in " ".join(r["reasons"]) for r in result.rejected_chunks)


def test_cross_crop_metadata_mismatch_and_tiny_chunk_rejected():
    rice_chunk = _chunk(
        "rice_p33_c0",
        "Apply tricyclazole fungicide for blast disease management in rice.",
        crop="rice",
        source="rice_production_and_protection.pdf",
        page=33,
    )
    tiny_fragment = _chunk("gn_p14_c0", "3.", crop="cotton", page=14)
    fisheries_chunk = _chunk(
        "cotton_fish_p5",
        "Maintain pond water quality and aquaculture netting during peak flood for fisheries.",
        crop="cotton",
        page=5,
    )

    result = validate_evidence(
        chunks=[rice_chunk, tiny_fragment, fisheries_chunk],
        query="How to manage disease in cotton?",
        crop="cotton",
        intent="disease",
    )

    assert result.is_valid is False
    assert result.valid_chunks == []
    assert len(result.rejected_chunks) == 3


def test_intent_specific_validation_rejects_wrong_intent_even_for_right_crop():
    spacing_chunk = _chunk(
        "cotton_spacing_p4",
        "For hybrid cotton cultivation follow recommended row spacing and seed rate during sowing.",
        crop="cotton",
        page=4,
    )
    fertilizer_chunk = _chunk(
        "cotton_fert_p10",
        "Apply recommended NPK, urea, and DAP fertilizer doses in cotton as basal and top dressing.",
        crop="cotton",
        page=10,
    )

    disease_res = validate_evidence(
        chunks=[spacing_chunk, fertilizer_chunk],
        query="How to control leaf curl disease in cotton?",
        crop="cotton",
        intent="disease",
    )
    assert disease_res.is_valid is False
    assert disease_res.valid_chunks == []

    nutrient_res = validate_evidence(
        chunks=[spacing_chunk, fertilizer_chunk],
        query="What fertilizer schedule is recommended for cotton?",
        crop="cotton",
        intent="nutrient_management",
    )
    assert nutrient_res.is_valid is True
    assert [c.chunk_id for c in nutrient_res.valid_chunks] == ["cotton_fert_p10"]


def test_no_explicit_target_crop_mention_fails_grounding():
    generic_irrigation = _chunk(
        "generic_p2",
        "Apply drip irrigation efficiently to conserve soil moisture during extended dry spells.",
        crop="cotton",
        page=2,
    )
    result = validate_evidence(
        chunks=[generic_irrigation],
        query="How to irrigate cotton during dry spells?",
        crop="cotton",
        intent="irrigation",
    )
    assert result.is_valid is False
    assert "did not explicitly confirm applicability" in result.reason


@pytest.mark.anyio
async def test_llm_service_refuses_unvalidated_and_cites_only_validated_chunks():
    service = LLMService()
    service.provider = "mock"
    weather = WeatherContext(location="Warangal", is_available=False, note="Test mode")

    bad_chunk = _chunk(
        "cotton_p11_c0",
        "Gujarat Stop irrigation 10-12 days before harvesting; harvest when 80-85% grains in the panicle are matured.",
        crop="cotton",
        page=11,
    )
    good_chunk = _chunk(
        "cotton_p6_c0",
        "Cotton fields should avoid water stagnation and use drip irrigation to reduce moisture stress.",
        crop="cotton",
        page=6,
    )

    # All invalid -> refusal, no sources, evidence_grounded=False
    adv_bad, src_bad, grounded_bad = await service.generate_advisory(
        query="When to harvest cotton?",
        crop="cotton",
        location="Warangal",
        weather=weather,
        chunks=[bad_chunk],
        intent="harvesting",
    )
    assert grounded_bad is False
    assert src_bad == []
    assert "no recommendation is generated" in adv_bad.lower()

    # Mixed -> cites ONLY validated chunk with exact source and page
    adv_ok, src_ok, grounded_ok = await service.generate_advisory(
        query="How to irrigate cotton?",
        crop="cotton",
        location="Warangal",
        weather=weather,
        chunks=[bad_chunk, good_chunk],
        intent="irrigation",
    )
    assert grounded_ok is True
    assert len(src_ok) == 1
    assert src_ok[0].source_id == "cotton_production_and_protection.pdf"
    assert src_ok[0].page == 6
    assert "Page 6" in adv_ok
    assert "Page 11" not in adv_ok
    assert "panicle" not in adv_ok.lower()


def test_hybrid_bm25_rrf_output_integrates_with_evidence_validation():
    class _FakeEmb:
        def embed_query(self, text: str):
            return [0.1, 0.2]

    class _FakeStore:
        def __init__(self, chunks):
            self._chunks = chunks

        def count(self):
            return len(self._chunks)

        def get_all_chunks(self, crop=None):
            return [c for c in self._chunks if not crop or c.crop == crop]

        def search(self, query_embedding, crop=None, top_k=4):
            return [c for c in self._chunks if not crop or c.crop == crop][:top_k]

    chunks = [
        _chunk(
            "cotton_p11_bad",
            "Gujarat Stop irrigation 10-12 days before harvesting; harvest when 80-85% grains in the panicle are matured.",
            crop="cotton",
            page=11,
        ),
        _chunk(
            "cotton_p6_good",
            "Cotton moisture stress management: apply drip irrigation and avoid water stagnation in cotton.",
            crop="cotton",
            page=6,
        ),
        _chunk(
            "rice_p1_decoy",
            "Rice irrigation schedule using AWD and drip trials.",
            crop="rice",
            source="rice_production_and_protection.pdf",
            page=1,
        ),
    ]

    retriever = RetrievalService(embedding=_FakeEmb(), store=_FakeStore(chunks))
    hybrid_results = retriever.retrieve(
        query="cotton drip irrigation moisture stress",
        crop="cotton",
        top_k=5,
        mode="hybrid",
        rrf_k=60,
    )
    assert len(hybrid_results) == 2
    assert all(c.crop == "cotton" for c in hybrid_results)

    validation = validate_evidence(
        chunks=hybrid_results,
        query="cotton drip irrigation moisture stress",
        crop="cotton",
        intent="irrigation",
    )
    assert validation.is_valid is True
    assert [c.chunk_id for c in validation.valid_chunks] == ["cotton_p6_good"]
    assert validation.rejected_chunks[0]["chunk_id"] == "cotton_p11_bad"
