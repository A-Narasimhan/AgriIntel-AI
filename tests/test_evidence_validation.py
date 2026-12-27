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
    object.__setattr__(service, "_provider_override", "mock") if False else setattr(service, "groq_api_key", None)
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
    assert "reliable supporting information was not found" in adv_bad.lower()
    assert "insufficient evidence for the harvesting intent" in adv_bad.lower()
    assert "no recommendation is provided" in adv_bad.lower()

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

        def all_chunks(self):
            return list(self._chunks)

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

    retriever = RetrievalService()
    retriever.embedding = _FakeEmb()
    retriever.vector_store = _FakeStore(chunks)
    trace = {}
    hybrid_results = retriever.retrieve(
        query="cotton drip irrigation moisture stress",
        crop="cotton",
        top_k=5,
        mode="hybrid",
        rrf_k=60,
        trace=trace,
    )
    assert [c.chunk_id for c in hybrid_results] == ["cotton_p6_good"]
    assert all(c.crop == "cotton" for c in hybrid_results)
    assert any(
        d["chunk_id"] == "cotton_p11_bad" and d["outcome"] == "rejected"
        for d in trace["filter_decisions"]
    )

    validation = validate_evidence(
        chunks=[chunks[0], *hybrid_results],
        query="cotton drip irrigation moisture stress",
        crop="cotton",
        intent="irrigation",
    )
    assert validation.is_valid is True
    assert [c.chunk_id for c in validation.valid_chunks] == ["cotton_p6_good"]
    assert validation.rejected_chunks[0]["chunk_id"] == "cotton_p11_bad"


def test_cotton_harvesting_rejects_boilerplate_and_citrus_and_accepts_picking():
    foreword = _chunk(
        "cotton_p1_c0",
        "FOREWORD This publication offers practical guidance on nutrient management and harvesting practices for cotton, rice, and maize.",
        crop="cotton",
        page=1,
    )
    intro = _chunk(
        "cotton_p2_c0",
        "INTRODUCTION Timely agro-advisories support harvesting, storage, and yield for cotton and other kharif crops.",
        crop="cotton",
        page=2,
    )
    citrus = _chunk(
        "cotton_p14_c1",
        "In Citrus plants of seven years or more age, apply 750 g of urea per plant and schedule harvesting carefully.",
        crop="cotton",
        page=14,
    )
    valid_pick = _chunk(
        "cotton_p39_c3",
        "Defoliant application in cotton at 60% boll burst enhances suitability of CO 17 for mechanical harvesting and picking.",
        crop="cotton",
        page=39,
    )

    res = validate_evidence(
        chunks=[foreword, intro, citrus, valid_pick],
        query="How should cotton harvesting be done?",
        crop="cotton",
        intent="harvesting",
    )
    assert res.is_valid is True
    assert [c.chunk_id for c in res.valid_chunks] == ["cotton_p39_c3"]
    assert {r["chunk_id"] for r in res.rejected_chunks} == {
        "cotton_p1_c0",
        "cotton_p2_c0",
        "cotton_p14_c1",
    }


def test_cotton_irrigation_rejects_herbicide_spray_water_only():
    herbicide_spray = _chunk(
        "cotton_p32_c3",
        "Cotton weed control: Stomp 30 EC can be applied as post-emergence after first irrigation in 200 litre of water to control broadleaf weeds.",
        crop="cotton",
        page=32,
    )
    valid_drip = _chunk(
        "cotton_p6_c0",
        "Cotton crop under dry conditions: use drip irrigation and avoid water stagnation to mitigate moisture stress.",
        crop="cotton",
        page=6,
    )

    res = validate_evidence(
        chunks=[herbicide_spray, valid_drip],
        query="What irrigation schedule is recommended for cotton?",
        crop="cotton",
        intent="irrigation",
    )
    assert res.is_valid is True
    assert [c.chunk_id for c in res.valid_chunks] == ["cotton_p6_c0"]
    assert res.rejected_chunks[0]["chunk_id"] == "cotton_p32_c3"
    assert any("incidental_spray_water_only" in r for r in res.rejected_chunks[0]["reasons"])


def test_soybean_yellow_mosaic_rejects_mixed_cowpea_and_accepts_ymv_synonym():
    mixed_cowpea = _chunk(
        "soy_p6_c1",
        "Jammu & Kashmir Soybean basal dose is incorporated during land preparation. "
        "Cowpea and moong suffer anthracnose and yellow mosaic symptoms on immature pods.",
        crop="soybean",
        source="soybean_management_advisory.pdf",
        page=6,
    )
    valid_ymv = _chunk(
        "soy_p24_ymv",
        "Soybean YMV management: control whitefly vector Bemisia tabaci with thiamethoxam seed treatment.",
        crop="soybean",
        source="soybean_management_advisory.pdf",
        page=24,
    )

    res = validate_evidence(
        chunks=[mixed_cowpea, valid_ymv],
        query="How to manage soybean yellow mosaic virus?",
        crop="soybean",
        intent="disease",
    )
    assert res.is_valid is True
    assert [c.chunk_id for c in res.valid_chunks] == ["soy_p24_ymv"]
    assert res.rejected_chunks[0]["chunk_id"] == "soy_p6_c1"
    assert any("mixed_crop_target_evidence_absent" in r for r in res.rejected_chunks[0]["reasons"])


def test_groundnut_tikka_rejects_toc_and_generic_disease_and_accepts_cercospora_synonym():
    toc_chunk = _chunk(
        "gn_p11_toc",
        "3. Foliar Disease Management Module for Groundnut (Karnataka and Gujarat) ................ 19",
        crop="groundnut",
        source="groundnut_protection_technologies_iigr.pdf",
        page=11,
    )
    generic_disease = _chunk(
        "gn_p20_gen",
        "Groundnut disease management using Trichoderma viride seed treatment against soil-borne fungi.",
        crop="groundnut",
        source="groundnut_protection_technologies_iigr.pdf",
        page=20,
    )
    synonym_cercospora = _chunk(
        "gn_p16_cercospora",
        "In groundnut, control Cercospora leaf spot disease by spraying tebuconazole 25 EC at 1 ml/L.",
        crop="groundnut",
        source="groundnut_production_guide.pdf",
        page=16,
    )

    res = validate_evidence(
        chunks=[toc_chunk, generic_disease, synonym_cercospora],
        query="How to control groundnut tikka disease?",
        crop="groundnut",
        intent="disease",
    )
    assert res.is_valid is True
    assert [c.chunk_id for c in res.valid_chunks] == ["gn_p16_cercospora"]
    rejected_map = {r["chunk_id"]: " ".join(r["reasons"]) for r in res.rejected_chunks}
    assert "table_of_contents_boilerplate" in rejected_map["gn_p11_toc"]
    assert "missing_query_specific_evidence" in rejected_map["gn_p20_gen"]


def test_maize_fall_armyworm_requires_specific_pest_and_local_maize_context():
    generic_pest = _chunk(
        "maize_p2_gen",
        "General maize pest management includes pheromone traps and need-based insecticide spray.",
        crop="maize",
        source="maize_production_and_protection.pdf",
        page=2,
    )
    mixed_rice_blight = _chunk(
        "maize_p35_mixed",
        "In rice, Rhizoctonia solani causes sheath blight with severe infestation in whorls. "
        "Maize hybrid sowing should be completed before July.",
        crop="maize",
        source="maize_production_and_protection.pdf",
        page=35,
    )
    valid_faw_synonym = _chunk(
        "maize_p37_faw",
        "Maize FAW (Spodoptera frugiperda) control: spray emamectin benzoate 5 SG into leaf whorls.",
        crop="maize",
        source="maize_production_and_protection.pdf",
        page=37,
    )

    res = validate_evidence(
        chunks=[generic_pest, mixed_rice_blight, valid_faw_synonym],
        query="How to control maize fall armyworm?",
        crop="maize",
        intent="pest",
    )
    assert res.is_valid is True
    assert [c.chunk_id for c in res.valid_chunks] == ["maize_p37_faw"]
    assert {r["chunk_id"] for r in res.rejected_chunks} == {"maize_p2_gen", "maize_p35_mixed"}


def test_rice_disease_rejects_fisheries_fingerlings_and_accepts_rice_blast():
    fish_fingerlings = _chunk(
        "rice_p57_fish",
        "Stock advanced fingerlings from the first week of July to ensure survival and disease-free stock. For feeding provide mash.",
        crop="rice",
        source="rice_production_and_protection.pdf",
        page=57,
    )
    valid_blast = _chunk(
        "rice_p33_blast",
        "For rice blast disease control, apply tricyclazole fungicide spray at early leaf blast symptoms.",
        crop="rice",
        source="rice_production_and_protection.pdf",
        page=33,
    )

    res = validate_evidence(
        chunks=[fish_fingerlings, valid_blast],
        query="How to manage rice blast disease?",
        crop="rice",
        intent="disease",
    )
    assert res.is_valid is True
    assert [c.chunk_id for c in res.valid_chunks] == ["rice_p33_blast"]
    assert res.rejected_chunks[0]["chunk_id"] == "rice_p57_fish"
    assert any("unrelated_crop_or_domain_content" in r for r in res.rejected_chunks[0]["reasons"])


def test_bm25_skips_dotted_toc_and_prefers_broader_query_term_coverage():
    from app.rag.bm25 import BM25Index

    toc = _chunk(
        "gn_toc",
        "Groundnut tikka disease management module .................. 24",
        crop="groundnut",
        source="groundnut_protection_technologies_iigr.pdf",
        page=11,
    )
    partial = _chunk(
        "gn_partial",
        "Groundnut disease disease disease management notes for kharif.",
        crop="groundnut",
        source="groundnut_protection_technologies_iigr.pdf",
        page=20,
    )
    full = _chunk(
        "gn_full",
        "Groundnut tikka disease control using fungicide spray.",
        crop="groundnut",
        source="groundnut_production_guide.pdf",
        page=16,
    )

    results = BM25Index([toc, partial, full]).search("groundnut tikka disease", crop="groundnut", top_k=5)
    ids = [c.chunk_id for c in results]
    assert "gn_toc" not in ids
    assert ids[0] == "gn_full"


def test_cotton_harvesting_rejects_unrelated_variety_passage_with_filler_words():
    variety_chunk = _chunk(
        "cotton_p32_c0",
        "Selection of varieties: To obtain higher yield, grow Bt cotton variety PAU Bt 2 and good hybrids recommended by PAU.",
        crop="cotton",
        page=32,
    )
    valid_harvest = _chunk(
        "cotton_p39_c3",
        "In cotton, defoliant at 60% boll burst supports mechanical harvesting and good fibre quality.",
        crop="cotton",
        page=39,
    )

    res = validate_evidence(
        chunks=[variety_chunk, valid_harvest],
        query="When and how should cotton be harvested to obtain good fibre quality?",
        crop="cotton",
        intent="harvesting",
    )
    assert res.is_valid is True
    assert "obtain" not in res.checks["specific_query_terms"]
    assert "good" not in res.checks["specific_query_terms"]
    assert [c.chunk_id for c in res.valid_chunks] == ["cotton_p39_c3"]
    assert [r["chunk_id"] for r in res.rejected_chunks] == ["cotton_p32_c0"]


def test_harvesting_intent_recognizes_harvest_harvesting_and_harvested():
    from app.services.query_service import query_service

    for q in [
        "When should I harvest cotton?",
        "Best cotton harvesting practices for boll burst",
        "When and how should cotton be harvested to obtain good fibre quality?",
    ]:
        crop, intent, _ = query_service.extract_context(q)
        assert crop == "cotton", f"Failed crop for: {q}"
        assert intent == "harvesting", f"Failed intent for: {q}"


def test_cotton_irrigation_accepts_stage_evidence_without_under_stopword():
    irrigation_stages = _chunk(
        "cotton_p6_stages",
        "In Bt cotton, apply drip irrigation at flowering and boll development stages to mitigate moisture stress.",
        crop="cotton",
        page=6,
    )

    res = validate_evidence(
        chunks=[irrigation_stages],
        query="What are the critical stages for irrigation in Bt cotton under water-limited conditions?",
        crop="cotton",
        intent="irrigation",
    )
    assert res.is_valid is True
    assert "under" not in res.checks["specific_query_terms"]
    assert [c.chunk_id for c in res.valid_chunks] == ["cotton_p6_stages"]


def test_groundnut_tikka_rejects_generic_management_evidence_without_tikka():
    generic_ipdm = _chunk(
        "gn_p29_ipdm",
        "Groundnut IPDM module: insect-pests and diseases are managed with seed treatment and monitoring.",
        crop="groundnut",
        source="groundnut_protection_technologies_iigr.pdf",
        page=29,
    )
    valid_tikka = _chunk(
        "gn_p16_tikka",
        "In groundnut, Cercospora leaf spot (tikka disease) can be managed with tebuconazole spray.",
        crop="groundnut",
        source="groundnut_production_guide.pdf",
        page=16,
    )

    res = validate_evidence(
        chunks=[generic_ipdm, valid_tikka],
        query="What are the symptoms of tikka disease in groundnut and how can it be managed?",
        crop="groundnut",
        intent="disease",
    )
    assert res.is_valid is True
    assert "managed" not in res.checks["specific_query_terms"]
    assert [c.chunk_id for c in res.valid_chunks] == ["gn_p16_tikka"]
    assert [r["chunk_id"] for r in res.rejected_chunks] == ["gn_p29_ipdm"]


def test_rice_disease_rejects_generic_fertilizer_passage_without_disease():
    fertilizer_only = _chunk(
        "rice_p99_fert",
        "Apply balanced fertilizer doses for common traditional rice varieties as they may have limited response and cause lodging.",
        crop="rice",
        source="rice_production_and_protection.pdf",
        page=99,
    )
    valid_rice_disease = _chunk(
        "rice_p32_dis",
        "Common diseases of rice: blast and brown spot can be managed using tricyclazole and IDM practices.",
        crop="rice",
        source="rice_production_and_protection.pdf",
        page=32,
    )

    res = validate_evidence(
        chunks=[fertilizer_only, valid_rice_disease],
        query="What are the common diseases affecting rice and how can they be managed?",
        crop="rice",
        intent="disease",
    )
    assert res.is_valid is True
    for filler in ("common", "affecting", "they", "managed"):
        assert filler not in res.checks["specific_query_terms"]
    assert [c.chunk_id for c in res.valid_chunks] == ["rice_p32_dis"]
    assert [r["chunk_id"] for r in res.rejected_chunks] == ["rice_p99_fert"]


def test_groundnut_tikka_matches_multiline_leaf_spot_and_normal_leaf_spot():
    multiline_leaf_spot = _chunk(
        "gn_p27_c1",
        "In groundnut, foliar spray of Trichoderma sp. manages late leaf\n \n \n spot disease effectively.",
        crop="groundnut",
        source="groundnut_protection_technologies_iigr.pdf",
        page=27,
    )
    normal_leaf_spot = _chunk(
        "gn_p29_c0",
        "In groundnut, Hexaconazole 5EC manages early and late leaf spot disease effectively.",
        crop="groundnut",
        source="groundnut_protection_technologies_iigr.pdf",
        page=29,
    )
    unrelated_crop = _chunk(
        "rice_p10_leaf_spot",
        "In rice, manage late leaf\n \n \n spot disease with fungicide spray.",
        crop="rice",
        source="rice_production_and_protection.pdf",
        page=10,
    )

    res = validate_evidence(
        chunks=[multiline_leaf_spot, normal_leaf_spot, unrelated_crop],
        query="What are the symptoms of tikka disease in groundnut and how can it be managed?",
        crop="groundnut",
        intent="disease",
    )
    assert res.is_valid is True
    assert [c.chunk_id for c in res.valid_chunks] == ["gn_p27_c1", "gn_p29_c0"]
    assert [r["chunk_id"] for r in res.rejected_chunks] == ["rice_p10_leaf_spot"]
    assert any("metadata_crop_mismatch" in r for r in res.rejected_chunks[0]["reasons"])


def test_groundnut_tikka_multiline_leaf_spot_still_rejects_mislabeled_other_crop():
    mislabeled_soybean = _chunk(
        "gn_mislabeled_soy",
        "In soybean, manage late leaf\n \n \n spot disease with recommended fungicide spray.",
        crop="groundnut",
        source="groundnut_production_guide.pdf",
        page=12,
    )

    res = validate_evidence(
        chunks=[mislabeled_soybean],
        query="How to control groundnut tikka disease?",
        crop="groundnut",
        intent="disease",
    )
    assert res.is_valid is False
    assert res.valid_chunks == []
    assert any("unrelated_crop_or_domain_content" in r for r in res.rejected_chunks[0]["reasons"])


def test_cotton_p11_c2_rejects_leaked_sesame_irrigation_before_cotton_heading():
    # Exact structure of cotton_production_and_protection_p11_c2_eaa5e4b1
    p11_c2 = _chunk(
        "cotton_production_and_protection_p11_c2_eaa5e4b1",
        "is a dry spell lasting more than 10 days, particularly during the ϐlowering or pod-\n"
        "ϐilling stages. Cotton\n"
        "For Bt cotton cultivation, select recommended hybrids suited to the region, such as "
        "GCHH 245, GCHH 177, RCH 2 BG-II, and JKCH 1947. The ideal sowing period is from "
        "mid-June to early July, coinciding with the onset of the monsoon. Land preparation "
        "should involve deep ploughing followed by harrowing to achieve good tilth. Before "
        "sowing, treat the seeds with Carbendazim or Thiram at 2 g/kg to prevent seed-borne "
        "diseases. The recommended spacing for Bt cotton hybrids is 120 cm × 60 cm, ensuring "
        "a proper plant population of approximately 13,000-15,000 plants per hectare. "
        "Fertilizer application should include 240 kg of nitrogen, 60 kg of phosphorus, and 60 "
        "kg of potassium per hectare.",
        crop="cotton",
        source="cotton_production_and_protection.pdf",
        page=11,
    )

    res = validate_evidence(
        chunks=[p11_c2],
        query="What are the critical stages for irrigation in Bt cotton under water-limited conditions?",
        crop="cotton",
        intent="irrigation",
    )
    assert res.is_valid is False
    assert res.valid_chunks == []
    assert any("intent_mismatch" in r for r in res.rejected_chunks[0]["reasons"])


def test_cotton_p6_c0_and_cicr_p3_c0_still_accepted_for_cotton_irrigation():
    p6_c0 = _chunk(
        "cotton_production_and_protection_p6_c0_1aedc7cc",
        "Andhra Pradesh\nCOMMERCIAL CROPS\nmust. Avoid water stagnation at all stages. "
        "Apply KNO or 19:19:19 @ 1.0 per cent as 3 foliar spray to mitigate moisture stress. Cotton\n"
        "Sowing during June to mid-July in red soils and July to mid-August in black soils. "
        "Avoid light red soils without irrigation facilities. "
        "Adopt drip irrigation for higher yield and water saving.",
        crop="cotton",
        source="cotton_production_and_protection.pdf",
        page=6,
    )
    cicr_p3_c0 = _chunk(
        "cotton_cicr_technologies_p3_c0_64c06136",
        "Crop Production Technologies\n"
        "4 Drip + Polymulch technology for enhancing yield of ELS cotton\n"
        "6 IOT and sensor-based irrigation to reduce the water footprint of cotton",
        crop="cotton",
        source="cotton_cicr_technologies.pdf",
        page=3,
    )

    res = validate_evidence(
        chunks=[p6_c0, cicr_p3_c0],
        query="What are the critical stages for irrigation in Bt cotton under water-limited conditions?",
        crop="cotton",
        intent="irrigation",
    )
    assert res.is_valid is True
    assert [c.chunk_id for c in res.valid_chunks] == [
        "cotton_production_and_protection_p6_c0_1aedc7cc",
        "cotton_cicr_technologies_p3_c0_64c06136",
    ]


def test_canonical_crop_heading_slicing_preserves_valid_evidence_for_other_crops():
    cases = [
        (
            "rice",
            "disease",
            "How to manage blast disease in rice?",
            "Prior section notes on irrigation schedule. Rice\n"
            "For rice blast disease control, spray tricyclazole 75 WP at early symptom stage.",
        ),
        (
            "maize",
            "pest",
            "How to manage fall armyworm in maize?",
            "Prior section notes on tillering stage nitrogen. Maize\n"
            "Fall Armyworm infestation in maize should be managed with emamectin benzoate.",
        ),
        (
            "groundnut",
            "disease",
            "How to manage tikka disease in groundnut?",
            "Prior section notes on seed spacing. Groundnut\n"
            "Manage tikka disease (late leaf spot) in groundnut with tebuconazole spray.",
        ),
        (
            "soybean",
            "weed",
            "Which herbicide is recommended for soybean weeds?",
            "Prior section notes on drainage. Soybean\n"
            "Apply pre-emergence herbicide diclosulam to manage weeds in soybean.",
        ),
    ]
    for crop, intent, query, text in cases:
        chk = _chunk(f"{crop}_valid_heading", text, crop=crop, source=f"{crop}.pdf", page=5)
        res = validate_evidence([chk], query=query, crop=crop, intent=intent)
        assert res.is_valid is True, f"Valid {crop} heading chunk wrongly rejected: {res.rejected_chunks}"
        assert [c.chunk_id for c in res.valid_chunks] == [f"{crop}_valid_heading"]


def test_ymv_symptom_sentence_keep_rejects_other_crop_and_non_advisory():
    mixed_chunk = _chunk(
        "soy_mixed_ymv_p52",
        "YMD caused by Mungbean Yellow Mosaic India Virus (MYMIV) affects soybean in Central India. "
        "Initially small yellow patches or spots appear on young leaves. "
        "Cowpea shows yellow mosaic mottling and chlorotic spots on young leaves. "
        "Table of Contents: YMV symptoms and mottling 52.",
        crop="soybean",
        source="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
        page=52,
    )

    sentences = LLMService._validated_evidence_sentences(
        query="How to identify yellow mosaic virus symptoms in soybean?",
        chunk=mixed_chunk,
        intent="disease",
        crop="soybean",
        crop_stage="vegetative",
    )

    assert any("yellow patches or spots" in s.lower() for s in sentences)
    assert all("cowpea" not in s.lower() for s in sentences)
    assert all("table of contents" not in s.lower() for s in sentences)
