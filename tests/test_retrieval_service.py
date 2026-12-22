"""Focused tests for candidate-pool expansion and intent-grounded retrieval."""

from collections import Counter

import pytest

from app.core.schemas import RetrievedChunk
from app.core.config import settings
from app.rag.metadata import has_conflicting_crop_heading
from app.services.llm_service import LLMService
from app.services.query_service import query_service
from app.services.retrieval_service import RetrievalService


class _FakeEmbedding:
    def __init__(self):
        self.queries = []

    def embed_query(self, query):
        self.queries.append(query)
        return [0.1, 0.2]


class _FakeVectorStore:
    def __init__(self, candidates):
        self.candidates = candidates
        self.search_kwargs = None

    def search(self, **kwargs):
        self.search_kwargs = kwargs
        return self.candidates[:kwargs["top_k"]]

    def count(self):
        return len(self.candidates)


def _chunk(text, topic=None, crop="cotton", chunk_id=None, page=None, source=None):
    return RetrievedChunk(
        text=text,
        source=source or "cotton_guide.pdf",
        title="Cotton Guide",
        crop=crop,
        page=page,
        topic=topic,
        chunk_id=chunk_id,
    )


def _retrieval_service(candidates):
    service = RetrievalService()
    service.embedding = _FakeEmbedding()
    vector_store = _FakeVectorStore(candidates)
    service.vector_store = vector_store
    return service, vector_store


def test_retrieval_expands_irrigation_candidate_pool():
    service, vector_store = _retrieval_service([])

    service.retrieve("cotton irrigation", crop="cotton", top_k=3, intent="irrigation")

    assert vector_store.search_kwargs["top_k"] == 20
    assert vector_store.search_kwargs["crop"] == "cotton"


def test_retrieval_expands_harvesting_candidate_pool():
    service, vector_store = _retrieval_service([])

    service.retrieve(
        "When should rice be harvested?",
        crop="rice",
        top_k=3,
        intent="harvesting",
    )

    assert vector_store.search_kwargs["top_k"] == 20
    assert vector_store.search_kwargs["crop"] == "rice"


def test_single_intent_search_uses_harvest_query_expansion():
    service, _ = _retrieval_service([])

    service.retrieve(
        "When should rice be harvested?",
        crop="rice",
        top_k=3,
        intent="harvesting",
        hybrid=False,
    )

    assert len(service.embedding.queries) == 1
    assert "maturity indicator" in service.embedding.queries[0]


def test_hybrid_fuses_lexical_candidates_with_semantic_candidates():
    semantic = _chunk(
        "Maize crop cultivation information.",
        crop="maize",
        chunk_id="semantic",
    )
    lexical = _chunk(
        "Fall Armyworm management in maize uses monitoring and control.",
        crop="maize",
        chunk_id="lexical",
    )
    service, _ = _retrieval_service([semantic, lexical])
    service._lexical_documents = [lexical]
    service._lexical_terms = [Counter(service._tokens(lexical.text))]
    service._lexical_document_frequency = Counter(service._tokens(lexical.text))

    results = service.retrieve(
        "How to control Fall Armyworm in maize?",
        crop="maize",
        top_k=2,
        intent="pest",
        hybrid=True,
    )

    assert results[0].chunk_id == "lexical"
    assert results[0].fusion_score is not None


def test_retrieval_trace_captures_actual_semantic_lexical_and_rrf_values():
    semantic = _chunk(
        "Cotton irrigation should be scheduled during flowering.",
        crop="cotton",
        chunk_id="semantic-cotton",
        page=9,
        source="cotton_irrigation.pdf",
    )
    semantic.score = 0.8123
    lexical = _chunk(
        "Schedule cotton irrigation during flowering.",
        crop="cotton",
        chunk_id="lexical-cotton",
        page=10,
        source="cotton_schedule.pdf",
    )
    service, _ = _retrieval_service([semantic])
    service._lexical_documents = [lexical]
    service._lexical_terms = [Counter(service._tokens(lexical.text))]
    service._lexical_document_frequency = Counter(service._tokens(lexical.text))
    trace = {}

    results = service.retrieve(
        "Cotton irrigation schedule",
        crop="cotton",
        top_k=2,
        intent="irrigation",
        hybrid=True,
        trace=trace,
    )

    assert trace["intent"] == "irrigation"
    assert trace["semantic_candidates"][0]["chunk_id"] == "semantic-cotton"
    assert trace["semantic_candidates"][0]["rank"] == 1
    assert trace["semantic_candidates"][0]["score"] == 0.8123
    assert trace["lexical_candidates"][0]["chunk_id"] == "lexical-cotton"
    assert trace["lexical_candidates"][0]["rank"] == 1
    assert trace["lexical_candidates"][0]["score_kind"] == "bm25"
    assert trace["rrf_k"] == 60
    assert trace["fusion_candidates"]
    for candidate in trace["fusion_candidates"]:
        assert candidate["fusion_score"] is not None
        assert candidate["final_rank"] is None
    assert trace["final_candidates"]
    assert trace["final_candidates"][0]["text"]
    assert results


def test_retrieval_trace_records_evidence_rejection_and_missing_metadata():
    rejected = _chunk(
        "Pest control for cotton can be monitored.",
        crop="maize",
        chunk_id="maize-pest",
        page=None,
        source="unknown",
    )
    rejected.title = "Agricultural Advisory Document"
    service, _ = _retrieval_service([rejected])
    service._lexical_documents = []
    service._lexical_terms = []
    service._lexical_document_frequency = Counter()
    trace = {}

    results = service.retrieve(
        "Cotton irrigation schedule",
        crop="cotton",
        top_k=2,
        intent="irrigation",
        hybrid=True,
        trace=trace,
    )

    assert results == []
    assert any(
        decision["outcome"] in ("rejected", "not_applied")
        for decision in trace["filter_decisions"]
    )
    assert trace["semantic_candidates"][0]["page"] is None
    assert trace["semantic_candidates"][0]["source"] is None
    assert trace["semantic_candidates"][0]["title"] is None


@pytest.mark.parametrize(
    "query",
    [
        "When should cotton be harvested?",
        "What are the signs of cotton boll maturity?",
    ],
)
def test_cotton_harvest_retrieval_recovers_maturity_passage_before_later_heading(
    query,
):
    passage = RetrievedChunk(
        text=(
            "Use plant growth regulators like NAA to minimize flower and boll "
            "drop, if observed. Harvest mature, dry bolls; avoid harvesting "
            "during or immediately after rain to prevent boll rotting."
        ),
        source="cotton_production_and_protection.pdf",
        title="Cotton Production and Protection",
        crop="cotton",
        page=26,
        chunk_id="cotton_production_and_protection_p26_c3_40474887",
    )
    service, _ = _retrieval_service([passage])
    service._lexical_documents = [passage]
    service._lexical_terms = [Counter(service._tokens(passage.text))]
    service._lexical_document_frequency = Counter(
        service._tokens(passage.text)
    )
    service._section_crop_for_chunk = lambda chunk: "pulse crops"
    crop, intent, stage = query_service.extract_context(query)
    trace = {}

    results = service.retrieve(
        query=query,
        crop=crop,
        top_k=4,
        intent=intent,
        intents=[intent],
        growth_stage=stage,
        trace=trace,
    )
    validated = LLMService._validated_evidence_sentences(
        query, results[0], intent, crop, stage
    ) if results else []

    assert crop == "cotton"
    assert intent == "harvesting"
    assert "open bolls" in service.embedding.queries[0]
    assert results == [passage]
    assert any("Harvest mature, dry bolls" in sentence for sentence in validated)
    assert trace["final_candidates"][0]["source"] == (
        "cotton_production_and_protection.pdf"
    )
    assert trace["final_candidates"][0]["page"] == 26
    assert any(
        decision["stage"] == "crop_context"
        and decision["outcome"] == "retained"
        and "inherited pulse heading follows it" in decision["reason"]
        for decision in trace["filter_decisions"]
    )


def test_cotton_harvest_section_exception_does_not_accept_pulse_passage():
    pulse_passage = _chunk(
        "PULSE CROPS: Harvest mature pods after ripening.",
        crop="cotton",
        chunk_id="pulse-harvest",
    )

    assert not RetrievalService._matches_crop_context(
        pulse_passage,
        "cotton",
        "When should cotton be harvested?",
        section_crop="pulse crops",
    )
    cotton_harvest_passage = _chunk(
        "Harvest mature, dry bolls.",
        crop="cotton",
        chunk_id="cotton-harvest",
    )
    assert not RetrievalService._matches_crop_context(
        cotton_harvest_passage,
        "cotton",
        "When should cotton be harvested?",
        section_crop="maize",
    )


def test_cotton_flowering_irrigation_passage_matches_explicit_stage():
    passage = _chunk(
        "Provide protective \nirrigation during long dry spells, particularly "
        "during flowering and boll \ndevelopment. Apply Pendimethalin @ 1.0 kg "
        "a.i./ha as pre-emergence herbicide; 157",
        crop="cotton",
        chunk_id="cotton-flowering-irrigation",
    )
    query = "When should I irrigate cotton during flowering and boll development?"

    assert RetrievalService._matches_any_intent(
        passage,
        query,
        ["irrigation"],
        "flowering / reproductive",
    )


@pytest.mark.parametrize(
    "query, crop, passage",
    [
        (
            "What should I do about brown planthopper in my paddy?",
            "rice",
            (
                "Regularly monitor rice fields for brown plant hopper "
                "infestations. If the pest population exceeds the economic "
                "threshold level, apply the documented control."
            ),
        ),
        (
            "How can aphids be managed in groundnut?",
            "groundnut",
            (
                "Application of Imidacloprid or Dimethoate effectively controls "
                "sucking pests like jassids, aphids, and whitefly."
            ),
        ),
        (
            "What should I do about girdle beetle in soybean?",
            "soybean",
            "Manage Girdle Beetle with Novaluron or Quinalphos spray.",
        ),
    ],
)
def test_plural_or_compound_pest_names_retain_matching_management_passages(
    query, crop, passage
):
    chunk = _chunk(passage, crop=crop, chunk_id="named-pest-evidence")

    assert "pest" in query_service.extract_intents(query)
    assert RetrievalService._named_pest_terms(query) == LLMService._named_pest_terms(query)
    assert RetrievalService._matches_any_intent(
        chunk,
        query,
        ["pest"],
    )
    assert LLMService._has_relevant_evidence(
        query,
        [chunk],
        intent="pest",
        crop=crop,
    )


def test_rrf_keeps_the_union_available_for_later_filtering():
    semantic = [
        _chunk(f"Cotton irrigation evidence {index}.", chunk_id=f"semantic-{index}")
        for index in range(20)
    ]
    lexical = [
        _chunk(f"Cotton irrigation evidence {index}.", chunk_id=f"lexical-{index}")
        for index in range(20)
    ]

    fused = RetrievalService._fuse_candidates(semantic, lexical, top_k=20)

    assert len(fused) == 40
    assert semantic[-1] in fused


def test_retrieval_returns_no_more_than_requested_top_k():
    candidates = [
        _chunk(
            f"Cotton irrigation should be scheduled at flowering; evidence {index}."
        )
        for index in range(10)
    ]
    service, _ = _retrieval_service(candidates)

    results = service.retrieve("cotton irrigation", crop="cotton", top_k=2, intent="irrigation")

    assert len(results) == 2


def test_telanganas_source_typo_is_normalized_for_region_filtering():
    passage = "Recommendation domain: Northern Telanagana zone of Telanagana state."

    assert RetrievalService._regional_scope(passage) == "Telangana"
    assert LLMService._regional_scope(passage) == "Telangana"


def test_contradictory_crop_category_headings_are_rejected():
    passages = (
        "OILSEED CROPS Selection of varieties: Recommended maize hybrids.",
        "PULSE CROPS For irrigated maize, apply the following fertilizer dose.",
    )
    for passage in passages:
        chunk = _chunk(passage, topic="nutrient_management", crop="maize")
        service, _ = _retrieval_service([chunk])
        assert service.retrieve(
            "What fertilizer dose is recommended for maize?",
            crop="maize",
            top_k=2,
            intent="nutrient_management",
        ) == []


def test_crop_category_heading_only_applies_to_following_section():
    passage = "Rice blast control is recommended. PULSE CROPS Use of varieties."
    heading_start = passage.index("PULSE CROPS")

    assert not has_conflicting_crop_heading(passage, "rice")
    assert not has_conflicting_crop_heading(
        passage, "rice", position=passage.index("Rice blast")
    )
    assert has_conflicting_crop_heading(
        passage, "rice", position=heading_start + len("PULSE CROPS")
    )


def test_cotton_irrigation_evidence_in_expanded_candidates_survives_filtering():
    candidates = [
        _chunk(f"Cotton variety selection evidence {index}.", topic="cultivation")
        for index in range(9)
    ]
    relevant = _chunk(
        "Cotton irrigation during flowering is important to avoid water stress.",
        topic="irrigation",
    )
    candidates.append(relevant)
    service, vector_store = _retrieval_service(candidates)

    results = service.retrieve("cotton irrigation", crop="cotton", top_k=2, intent="irrigation")

    assert vector_store.search_kwargs["top_k"] == 20
    assert results == [relevant]
    assert LLMService._has_relevant_evidence("cotton irrigation during flowering", results)


def test_non_irrigation_text_is_rejected_by_existing_grounding_safeguard():
    irrelevant_chunks = [
        _chunk("Apply nitrogen fertilizer and urea to support cotton growth.", topic="fertilizer"),
        _chunk("Select cotton varieties suitable for the flowering stage.", topic="cultivation"),
    ]

    for chunk in irrelevant_chunks:
        assert not LLMService._has_relevant_evidence(
            "What irrigation is needed for cotton?", [chunk]
        )


def test_named_disease_evidence_is_ranked_and_generic_disease_text_is_excluded():
    candidates = [
        _chunk(
            "Rice seed treatment and general cultivation practices reduce disease risk.",
            topic="disease",
            crop="rice",
        ),
        _chunk(
            "Jammu and Kashmir rice varieties are selected for local conditions.",
            topic="cultivation",
            crop="rice",
        ),
        _chunk(
            "Blast disease causes lesions; manage blast with field sanitation and a recommended fungicide.",
            topic="disease management",
            crop="rice",
        ),
    ]
    service, vector_store = _retrieval_service(candidates)

    results = service.retrieve(
        "How to control blast disease in paddy fields?",
        crop="rice",
        top_k=3,
        intent="disease",
    )

    assert vector_store.search_kwargs["crop"] == "rice"
    assert [chunk.text for chunk in results] == [candidates[2].text]


def test_named_disease_grounding_rejects_other_disease_evidence():
    generic_chunk = _chunk(
        "Rice seed treatment helps prevent disease and supports healthy cultivation.",
        topic="disease management",
    )
    assert not LLMService._has_relevant_evidence(
        "How to control blast disease in paddy fields?",
        [generic_chunk],
        intent="disease",
        crop="rice",
    )


def test_rice_blast_retrieval_prefers_symptoms_and_control_over_generic_context():
    candidates = [
        _chunk(
            "Jammu and Kashmir rice varieties are selected for local conditions.",
            topic="cultivation",
        ),
        _chunk(
            "Rice seedling diseases are reduced through good nursery hygiene.",
            topic="disease",
            crop="rice",
        ),
        _chunk(
            "Rice blast symptoms include spindle-shaped lesions on leaves and necks. "
            "For blast control, remove infected debris and use the recommended fungicide.",
            topic="disease management",
            crop="rice",
        ),
    ]
    service, _ = _retrieval_service(candidates)

    results = service.retrieve(
        "What are rice blast symptoms and how can I control blast?",
        crop="rice",
        top_k=4,
        intent="disease",
    )

    assert [chunk.text for chunk in results] == [candidates[2].text]
    assert LLMService._has_relevant_evidence(
        "What are rice blast symptoms and how can I control blast?",
        results,
        intent="disease",
        crop="rice",
    )


def test_combined_rice_query_keeps_page_44_blast_and_irrigation_evidence():
    blast = _chunk(
        "To control blast disease in paddy, treat seeds with Tricyclazole and "
        "spray Propiconazole for rice blast management.",
        topic="disease management",
        crop="rice",
        chunk_id="rice-page-44-blast",
        page=44,
        source="rice_production_and_protection.pdf",
    )
    unrelated_maize = _chunk(
        "Plant protection: banded leaf and sheath blight disease in maize can be "
        "effectively managed through an integrated approach. Spray of hexaconazole "
        "5% EC 1000 ml or mancozeb 75 WP 1.5-2.0 kg or isoprothiolane 40% EC "
        "750 ml/ha for of blast and sheath blight disease management in rice.",
        topic="disease management",
        crop="rice",
        chunk_id="rice-page-90-maize",
        page=90,
        source="rice_production_and_protection.pdf",
    )
    irrigation = _chunk(
        "Rice irrigation should be scheduled during flowering to maintain "
        "suitable soil moisture and avoid crop stress.",
        topic="irrigation",
        crop="rice",
        chunk_id="rice-irrigation",
        page=24,
    )
    service, _ = _retrieval_service([unrelated_maize, blast, irrigation])

    results = service.retrieve(
        "How should rice blast be controlled and irrigation managed at flowering?",
        crop="rice",
        top_k=2,
        intents=["disease", "irrigation"],
        growth_stage="flowering",
        hybrid=False,
        rerank=False,
    )

    assert {chunk.chunk_id for chunk in results} == {
        "rice-page-44-blast",
        "rice-irrigation",
    }


def test_source_topic_metadata_does_not_satisfy_requested_intent():
    topic_only = _chunk(
        "Maintain cotton spacing and apply the recommended basal fertilizer.",
        topic="irrigation",
    )
    service, _ = _retrieval_service([topic_only])

    results = service.retrieve(
        "What irrigation is needed for cotton?",
        crop="cotton",
        top_k=2,
        intent="irrigation",
    )

    assert results == []


def test_crop_metadata_does_not_admit_explicitly_other_crop_passages():
    banana_passage = _chunk(
        "Banana irrigation is adjusted by season and applied around each palm.",
        topic="irrigation",
        crop="groundnut",
    )
    sesame_passage = _chunk(
        "Sesame requires water during long dry spells.",
        topic="irrigation",
        crop="cotton",
    )
    pigeonpea_passage = _chunk(
        "Pigeonpea/Arhar: UPAS-120, Bahar, Pusa9 and Asha.",
        topic="cultivation",
        crop="groundnut",
    )
    service, _ = _retrieval_service(
        [banana_passage, sesame_passage, pigeonpea_passage]
    )

    groundnut_results = service.retrieve(
        "How should groundnut irrigation be managed?",
        crop="groundnut",
        top_k=2,
        intent="irrigation",
    )
    cotton_results = service.retrieve(
        "What irrigation is needed for cotton?",
        crop="cotton",
        top_k=2,
        intent="irrigation",
    )
    pigeonpea_results = service.retrieve(
        "Which varieties should I grow for groundnut?",
        crop="groundnut",
        top_k=2,
        intent="cultivation",
    )

    assert groundnut_results == []
    assert cotton_results == []
    assert pigeonpea_results == []


def test_pest_name_does_not_override_conflicting_crop_metadata():
    groundnut_bollworm = _chunk(
        "Bollworm control can be managed using pheromone traps and Spinosad "
        "when pests reach threshold levels.",
        topic="pest_management",
        crop="groundnut",
    )
    service, _ = _retrieval_service([groundnut_bollworm])

    results = service.retrieve(
        "How should pink bollworm be managed in cotton?",
        crop="cotton",
        top_k=2,
        intent="pest",
    )

    assert results == []


def test_crop_filter_uses_previous_chunk_to_detect_section_continuation():
    sesame_heading = _chunk(
        "Sesame water management during long dry spells.",
        topic="irrigation",
        crop="cotton",
    )
    sesame_continuation = _chunk(
        "However, maintain soil moisture with light irrigations during dry spells.",
        topic="irrigation",
        crop="cotton",
    )

    assert not RetrievalService._matches_crop_context(
        sesame_continuation,
        "cotton",
        "cotton irrigation during dry spells",
        previous_chunk=sesame_heading,
    )


def test_crop_filter_uses_nearest_same_page_heading_across_multiple_chunks():
    heading = _chunk(
        "Sesame",
        crop="cotton",
        chunk_id="mixed_p11_c0_heading",
        page=11,
        source="mixed_crops.pdf",
    )
    bridge = _chunk(
        "Water management during prolonged dry spells.",
        crop="cotton",
        chunk_id="mixed_p11_c1_bridge",
        page=11,
        source="mixed_crops.pdf",
    )
    continuation = _chunk(
        "Maintain soil moisture with light irrigations during dry spells.",
        topic="irrigation",
        crop="cotton",
        chunk_id="mixed_p11_c2_passage",
        page=11,
        source="mixed_crops.pdf",
    )

    class _PageAwareVectorStore(_FakeVectorStore):
        def all_chunks(self):
            return [heading, bridge, continuation]

    service = RetrievalService()
    service.embedding = _FakeEmbedding()
    service.vector_store = _PageAwareVectorStore([continuation])
    service._lexical_documents = [heading, bridge, continuation]

    assert service.retrieve(
        "cotton irrigation during dry spells",
        crop="cotton",
        top_k=2,
        intent="irrigation",
        hybrid=False,
    ) == []


def test_crop_filter_carries_fruit_section_heading_across_page_boundary():
    section_heading = _chunk(
        "FRUIT CROPS",
        crop="cotton",
        chunk_id="mixed_p37_c12_heading",
        page=37,
        source="mixed_crops.pdf",
    )
    fruit_harvest = _chunk(
        "Harvesting and Yield: Harvest when fruits are fully ripe.",
        topic="harvesting",
        crop="cotton",
        chunk_id="mixed_p38_c7_passage",
        page=38,
        source="mixed_crops.pdf",
    )

    class _PageAwareVectorStore(_FakeVectorStore):
        def all_chunks(self):
            return [section_heading, fruit_harvest]

    service = RetrievalService()
    service.embedding = _FakeEmbedding()
    service.vector_store = _PageAwareVectorStore([fruit_harvest])
    service._lexical_documents = [section_heading, fruit_harvest]

    assert service.retrieve(
        "When should cotton be harvested?",
        crop="cotton",
        top_k=2,
        intent="harvesting",
        hybrid=False,
    ) == []


def test_crop_filter_does_not_use_summer_moong_harvest_as_cotton_evidence():
    crop_heading = _chunk(
        "Summer moong\nSeed rate and sowing management.",
        crop="cotton",
        chunk_id="mixed_p12_c0_heading",
        page=12,
        source="mixed_crops.pdf",
    )
    section_label = _chunk(
        "COMMERCIAL CROP",
        crop="cotton",
        chunk_id="mixed_p12_c1_label",
        page=12,
        source="mixed_crops.pdf",
    )
    moong_harvest = _chunk(
        "Harvest the crop at ripening of 70-80 percent pods.",
        topic="harvesting",
        crop="cotton",
        chunk_id="mixed_p12_c2_passage",
        page=12,
        source="mixed_crops.pdf",
    )

    class _PageAwareVectorStore(_FakeVectorStore):
        def all_chunks(self):
            return [crop_heading, section_label, moong_harvest]

    service = RetrievalService()
    service.embedding = _FakeEmbedding()
    service.vector_store = _PageAwareVectorStore([moong_harvest])
    service._lexical_documents = [crop_heading, section_label, moong_harvest]

    assert service.retrieve(
        "When should cotton be harvested?",
        crop="cotton",
        top_k=2,
        intent="harvesting",
        hybrid=False,
    ) == []


@pytest.mark.parametrize(
    ("crop", "intent", "query"),
    [
        (crop, intent, query)
        for crop in ("rice", "cotton", "maize", "groundnut", "soybean")
        for intent, query in (
            (
                "harvesting",
                f"When should {crop} be harvested?",
            ),
            (
                "irrigation",
                f"What irrigation management is used for {crop}?",
            ),
            (
                "pest",
                f"How to manage insect pests in {crop}?",
            ),
            (
                "disease",
                f"How to manage diseases in {crop}?",
            ),
            (
                "nutrient_management",
                f"What fertilizer nutrient management is used for {crop}?",
            ),
        )
    ],
)
def test_crop_intent_classification_covers_each_supported_crop(crop, intent, query):
    assert query_service.extract_query_crop(query) == crop
    assert intent in query_service.extract_intents(query)


def test_harvest_intent_rejects_maturity_mentions_without_harvest_guidance():
    unrelated = _chunk(
        "The crop approaches maturity, so relay cropping may be considered.",
        crop="rice",
    )
    fodder = _chunk(
        "Harvest the maize and fodder mixture at the milk-ripe to dough stage.",
        crop="maize",
    )

    assert not RetrievalService._matches_intent(
        unrelated, "harvesting", "When should rice be harvested?"
    )
    assert not RetrievalService._matches_intent(
        fodder, "harvesting", "When should maize grain be harvested?"
    )


def test_crop_filter_keeps_tikka_evidence_before_a_next_crop_section():
    tikka_passage = _chunk(
        "For management of tikka disease or brown spots on leaves, "
        "Dithane M-45 should be sprayed. Pulses such as chickpea suffer "
        "white powdery fungal growth on leaves.",
        topic="tikka_disease, water_management",
        crop="groundnut",
    )
    service, _ = _retrieval_service([tikka_passage])

    results = service.retrieve(
        "How should Tikka disease be controlled in groundnut?",
        crop="groundnut",
        top_k=2,
        intent="disease",
    )

    assert results == [tikka_passage]


def test_groundnut_tikka_retrieval_requires_tikka_evidence():
    candidates = [
        _chunk(
            "Groundnut varieties should be selected for the local growing season.",
            topic="cultivation",
            crop="groundnut",
        ),
        _chunk(
            "Tikka disease causes dark brown circular leaf spots. "
            "Control it with field sanitation and the recommended fungicide.",
            topic="disease management",
            crop="groundnut",
        ),
        _chunk(
            "Groundnut irrigation should be scheduled during pod development.",
            topic="irrigation",
            crop="groundnut",
        ),
    ]
    service, _ = _retrieval_service(candidates)

    results = service.retrieve(
        "How do I identify and control tikka disease in groundnut?",
        crop="groundnut",
        top_k=4,
        intent="disease",
    )

    assert [chunk.text for chunk in results] == [candidates[1].text]
    assert LLMService._has_relevant_evidence(
        "How do I identify and control tikka disease in groundnut?",
        results,
        intent="disease",
        crop="groundnut",
    )


def test_groundnut_tikka_query_prioritizes_direct_page_three_evidence():
    generic_leaf_spot = [
        _chunk(
            f"Groundnut early leaf spot control uses fungicide option {index}.",
            topic="disease_management",
            crop="groundnut",
        )
        for index in range(9)
    ]
    page_three_tikka = _chunk(
        "Tebuconazole per liter of water for control of Tikka leaf spot and spray "
        "twice at an interval of 15 days.",
        topic="disease_management",
        crop="groundnut",
        chunk_id="groundnut_production_guide_p3_c2_e93fa6c9",
        page=3,
        source="groundnut_production_guide.pdf",
    )
    service, _ = _retrieval_service(generic_leaf_spot + [page_three_tikka])

    results = service.retrieve(
        "How should Tikka disease be controlled in groundnut?",
        crop="groundnut",
        top_k=4,
        intents=["disease"],
    )

    assert results[0] == page_three_tikka
    assert results[0].page == 3
    assert results[0].source == "groundnut_production_guide.pdf"


def test_groundnut_tikka_evidence_on_pages_three_and_sixteen_remains_valid():
    passages = (
        (
            3,
            "Tebuconazole per liter of water for control of Tikka leaf spot and "
            "spray twice at an interval of 15 days.",
        ),
        (
            16,
            "For management of tikka disease or brown spots on leaves, Dithane "
            "M-45 should be sprayed at 1.25 kg /ha.",
        ),
    )
    query = "How should Tikka disease be controlled in groundnut?"

    for page, text in passages:
        chunk = _chunk(
            text,
            topic="disease_management",
            crop="groundnut",
            page=page,
            source="groundnut_production_guide.pdf",
        )
        service, _ = _retrieval_service([chunk])

        assert service.retrieve(
            query,
            crop="groundnut",
            top_k=2,
            intent="disease",
        ) == [chunk]
        assert LLMService._has_relevant_evidence(
            query, [chunk], intent="disease", crop="groundnut"
        )


def test_groundnut_flowering_and_peg_penetration_irrigation_is_retrieved():
    irrigation = _chunk(
        "Provide supplemental irrigation 20 mm at flowering and peg penetration stage.",
        topic="water_management",
        crop="groundnut",
        chunk_id="groundnut-p2-irrigation",
    )
    service, _ = _retrieval_service([
        _chunk(
            "Groundnut varieties are selected for the local growing season.",
            topic="cultivation",
            crop="groundnut",
        ),
        irrigation,
    ])

    results = service.retrieve(
        "What supplemental irrigation is recommended for groundnut at flowering "
        "and peg penetration?",
        crop="groundnut",
        top_k=4,
        intents=["irrigation"],
    )

    assert irrigation in results
    assert LLMService._has_relevant_evidence(
        "What supplemental irrigation is recommended for groundnut at flowering "
        "and peg penetration?",
        results,
        intent="irrigation",
        crop="groundnut",
    )


def test_combined_groundnut_disease_and_irrigation_query_covers_both_intents():
    disease = _chunk(
        "Groundnut Tikka leaf spot can be managed with the recommended fungicide.",
        topic="disease_management",
        crop="groundnut",
        chunk_id="groundnut-tikka",
    )
    irrigation = _chunk(
        "Provide supplemental irrigation 20 mm at flowering and peg penetration stage.",
        topic="water_management",
        crop="groundnut",
        chunk_id="groundnut-irrigation",
    )
    service, _ = _retrieval_service([disease, irrigation])
    query = (
        "How can Tikka disease be managed in groundnut, and what supplemental "
        "irrigation is needed during flowering and peg penetration?"
    )

    results = service.retrieve(
        query,
        crop="groundnut",
        top_k=4,
        intents=["disease", "irrigation"],
    )

    assert disease in results
    assert irrigation in results
    assert LLMService._has_relevant_evidence(
        query, results, intent="disease", crop="groundnut"
    )
    assert LLMService._has_relevant_evidence(
        query, results, intent="irrigation", crop="groundnut"
    )


def test_combined_query_retrieves_page_nine_irrigation_independently():
    disease = _chunk(
        "Tebuconazole per liter of water for control of Tikka leaf spot and spray "
        "twice at an interval of 15 days.",
        crop="groundnut",
        chunk_id="groundnut_production_guide_p3_c2_evidence",
        page=3,
        source="groundnut_production_guide.pdf",
    )
    section_heading = _chunk(
        "Gujarat Groundnut SOUTH SAURASHTRA",
        crop="groundnut",
        chunk_id="groundnut_production_guide_p9_c0_heading",
        page=9,
        source="groundnut_production_guide.pdf",
    )
    section_context = _chunk(
        "Gujarat includes the districts in the recommendation domain.",
        crop="groundnut",
        chunk_id="groundnut_production_guide_p9_c3_context",
        page=9,
        source="groundnut_production_guide.pdf",
    )
    irrigation = _chunk(
        "Timely irrigation is crucial, especially during flowering, pegging, and "
        "pod development stages in case of dry spells.",
        crop="groundnut",
        chunk_id="groundnut_production_guide_p9_c8_irrigation",
        page=9,
        source="groundnut_production_guide.pdf",
    )

    class _IntentEmbedding:
        queries = []

        def embed_query(self, query):
            self.queries.append(query)
            return [1.0, 0.0] if "irrigation water management" in query else [0.0, 1.0]

    class _IntentVectorStore:
        def search(self, query_embedding, crop, top_k):
            return [irrigation] if query_embedding[0] else [disease]

        def count(self):
            return 1

        def all_chunks(self):
            return [section_heading, section_context, irrigation, disease]

    service = RetrievalService()
    service.embedding = _IntentEmbedding()
    service.vector_store = _IntentVectorStore()
    service._lexical_documents = []
    service._lexical_terms = []
    service._lexical_document_frequency = Counter()
    query = "What are the recommended practices for Tikka disease and water management?"

    results = service.retrieve(
        query,
        crop="groundnut",
        location="Guntur",
        growth_stage="pegging",
        top_k=4,
        intents=["disease", "irrigation"],
        hybrid=False,
    )

    assert disease in results
    assert irrigation in results
    assert irrigation.regional_scope == "Gujarat / South Saurashtra"
    assert len(service.embedding.queries) == 2
    assert all("groundnut" in focused for focused in service.embedding.queries)
    assert all("Guntur" in focused and "pegging" in focused for focused in service.embedding.queries)
    assert LLMService._has_relevant_evidence(
        query, [irrigation], intent="irrigation", crop="groundnut", crop_stage="pegging"
    )


def test_groundnut_contents_passage_with_drip_irrigation_is_rejected():
    contents = _chunk(
        "Optimum irrigation levels and hydrogel levels for higher productivity of "
        "kharif groundnut 13. Fertilizer doses and optimum plant population for "
        "groundnut under drip irrigation 14. Integrated phosphorus management.",
        topic="irrigation",
        crop="groundnut",
    )

    service, _ = _retrieval_service([contents])

    assert service.retrieve(
        "What irrigation management is recommended for groundnut?",
        crop="groundnut",
        top_k=4,
        intent="irrigation",
    ) == []
    assert not LLMService._has_relevant_evidence(
        "What irrigation management is recommended for groundnut?",
        [contents],
        intent="irrigation",
        crop="groundnut",
    )


def test_stage_specific_irrigation_must_match_explicit_growth_stage():
    flowering_only = _chunk(
        "Groundnut irrigation should be scheduled during flowering.",
        crop="groundnut",
    )
    pegging = _chunk(
        "Provide supplemental irrigation during pegging to support pod formation.",
        crop="groundnut",
    )
    query = "What irrigation is recommended for groundnut?"

    assert not LLMService._has_relevant_evidence(
        query, [flowering_only], intent="irrigation", crop="groundnut",
        crop_stage="pegging",
    )
    assert LLMService._has_relevant_evidence(
        query, [pegging], intent="irrigation", crop="groundnut",
        crop_stage="pegging",
    )


def test_lower_ranked_cotton_irrigation_stages_survive_final_selection():
    decoys = [
        _chunk(
            f"Cotton irrigation guidance discusses vegetative growth; example {index}.",
            topic="irrigation",
            chunk_id=f"cotton-decoy-{index}",
        )
        for index in range(13)
    ]
    irrigation = _chunk(
        "Irrigation: The first irrigation should be given 4 to 6 weeks after sowing "
        "and subsequent ones at intervals of two or three weeks. Cotton must not "
        "suffer water stress during flowering and fruiting stages.",
        topic="irrigation",
        chunk_id="cotton-stage-irrigation",
    )
    service, _ = _retrieval_service(decoys + [irrigation])

    results = service.retrieve(
        "What are critical stages for irrigation in Bt cotton under water-limited conditions?",
        crop="cotton",
        top_k=4,
        intents=["irrigation"],
    )

    assert irrigation in results
    assert results[0] == irrigation


def test_cotton_grounding_rejects_tomato_irrigation_under_cotton_metadata():
    tomato = _chunk(
        "ICAR Advisory\nTomato\nIntercropping with Bt cotton is encouraged. "
        "Tomato irrigation should be increased during flowering and fruiting.",
        topic="irrigation",
        crop="cotton",
    )
    service, _ = _retrieval_service([tomato])

    assert not LLMService._has_relevant_evidence(
        "What irrigation stages are important for cotton?",
        [tomato],
        intent="irrigation",
        crop="cotton",
    )
    assert service.retrieve(
        "What irrigation stages are important for cotton?",
        crop="cotton",
        top_k=4,
        intents=["irrigation"],
    ) == []


def test_generic_moisture_stress_does_not_ground_cotton_irrigation():
    stress_only = _chunk(
        "Cotton may experience moisture stress during flowering and fruiting.",
        topic="irrigation",
        crop="cotton",
    )

    assert not LLMService._has_relevant_evidence(
        "What irrigation stages are important for cotton?",
        [stress_only],
        intent="irrigation",
        crop="cotton",
    )


def test_tikka_topic_metadata_does_not_make_a_table_of_contents_relevant():
    table_of_contents = _chunk(
        "Foliar Disease Management Module for Groundnut. Contents: pages 19-24.",
        topic="pest_management, tikka_disease, disease_control",
        crop="groundnut",
    )

    service, _ = _retrieval_service([table_of_contents])
    results = service.retrieve(
        "How do I identify and control tikka disease in groundnut?",
        crop="groundnut",
        top_k=4,
        intent="disease",
    )

    assert results == []


def test_disease_candidate_pool_expands_for_lower_ranked_specific_evidence():
    candidates = [
        _chunk(f"Groundnut varieties and general disease context {index}.", topic="disease", crop="groundnut")
        for index in range(19)
    ]
    candidates.append(
        _chunk(
            "Early leaf spot symptoms appear as lesions. Apply the recommended fungicide for control.",
            topic="tikka_disease, disease_control",
            crop="groundnut",
        )
    )
    service, vector_store = _retrieval_service(candidates)

    results = service.retrieve(
        "How do I identify and control tikka disease in groundnut?",
        crop="groundnut",
        top_k=4,
        intent="disease",
    )

    assert vector_store.search_kwargs["top_k"] == 20
    assert len(results) == 1
    assert "Early leaf spot" in results[0].text


def test_broad_pest_query_excludes_crop_metadata_only_passages():
    candidates = [
        _chunk(
            "Cotton sowing dates and moisture conservation practices.",
            topic="pest_management",
        ),
        _chunk(
            "Cotton seed treatment and weed control recommendations.",
            topic="pest_management",
        ),
    ]
    service, _ = _retrieval_service(candidates)

    results = service.retrieve(
        "How to manage a cotton pest?",
        crop="cotton",
        top_k=4,
        intent="pest",
    )

    assert results == []
    assert not LLMService._has_relevant_evidence(
        "How to manage a cotton pest?",
        candidates,
        intent="pest",
        crop="cotton",
    )


def test_disease_display_evidence_excludes_named_but_task_irrelevant_passages():
    blast_context = _chunk(
        "Rice blast is common in some rice-growing areas.",
        topic="disease management",
        crop="rice",
    )
    blast_management = _chunk(
        "Rice blast can be controlled with field sanitation and the recommended fungicide.",
        topic="disease management",
        crop="rice",
    )

    assert not LLMService._chunk_supports_disease_aspect(
        blast_context.text,
        "How to manage blast disease in rice",
    )
    assert LLMService._chunk_supports_disease_aspect(
        blast_management.text,
        "How to manage blast disease in rice",
    )


def test_warangal_prefers_general_or_local_blast_evidence_over_jammu_guidance():
    candidates = [
        _chunk(
            "Jammu and Kashmir fungicidal management: blast control requires scheduled sprays.",
            topic="disease management",
            crop="rice",
        ),
        _chunk(
            "Rice blast management in India includes field sanitation and recommended fungicide use.",
            topic="disease management",
            crop="rice",
        ),
    ]
    service, _ = _retrieval_service(candidates)

    results = service.retrieve(
        "How to manage blast disease in rice",
        crop="rice",
        top_k=4,
        intent="disease",
        location="Warangal",
    )

    assert len(results) == 1
    assert results[0].regional_scope is None


def test_region_scope_is_preserved_for_source_labeling():
    chunk = _chunk(
        "Jammu and Kashmir fungicidal management: blast control requires scheduled sprays.",
        topic="disease management",
        crop="rice",
    )
    service, _ = _retrieval_service([chunk])

    results = service.retrieve(
        "How to manage blast disease in rice",
        crop="rice",
        top_k=4,
        intent="disease",
    )

    assert results[0].regional_scope == "Jammu and Kashmir"


def test_location_regions_cover_guntur_rajasthan_and_maharashtra():
    assert RetrievalService._location_regions("Guntur") == ("Andhra Pradesh",)
    assert RetrievalService._location_regions("Rajasthan") == ("Rajasthan",)
    assert RetrievalService._location_regions("Maharashtra") == ("Maharashtra",)


def test_enhanced_retrieval_deduplicates_repeated_passages():
    duplicate = _chunk(
        "Cotton irrigation should be provided during flowering to prevent water stress."
    )
    service, _ = _retrieval_service([duplicate, _chunk(duplicate.text)])

    results = service.retrieve(
        "cotton irrigation during flowering",
        crop="cotton",
        top_k=4,
        intent="irrigation",
    )

    assert len(results) == 1


def test_baseline_mode_preserves_semantic_candidate_order():
    candidates = [
        _chunk("Cotton variety selection evidence.", topic="cultivation"),
        _chunk("Cotton irrigation during flowering.", topic="irrigation"),
    ]
    service, _ = _retrieval_service(candidates)

    results = service.retrieve(
        "cotton irrigation",
        crop="cotton",
        top_k=2,
        intent="irrigation",
        mode="baseline",
    )

    assert results == candidates


def test_crop_filter_falls_back_when_persistent_store_has_no_crop_matches():
    candidates = [
        _chunk(
            "General irrigation should be scheduled during flowering.",
            crop="general",
        )
    ]
    service, vector_store = _retrieval_service(candidates)
    calls = []
    original_search = vector_store.search

    def search(**kwargs):
        calls.append(kwargs)
        if kwargs["crop"] == "cotton":
            return []
        return original_search(**kwargs)

    vector_store.search = search
    results = service.retrieve(
        "cotton irrigation during flowering",
        crop="cotton",
        top_k=2,
        intent="irrigation",
    )

    assert len(calls) == 2
    assert calls[0]["crop"] == "cotton"
    assert calls[1]["crop"] is None
    assert results == candidates


def test_crop_filter_merges_unfiltered_candidates_when_crop_pool_is_small():
    crop_chunk = _chunk(
        "Cotton irrigation should be scheduled during flowering.",
        topic="irrigation",
    )
    general_chunk = _chunk(
        "General irrigation should be scheduled during flowering.",
        topic="irrigation",
        crop="general",
    )
    service, vector_store = _retrieval_service([crop_chunk, general_chunk])

    def search(**kwargs):
        if kwargs["crop"] == "cotton":
            return [crop_chunk]
        return [crop_chunk, general_chunk]

    vector_store.search = search
    results = service.retrieve(
        "cotton irrigation during flowering",
        crop="cotton",
        top_k=2,
        intent="irrigation",
    )

    assert results == [crop_chunk, general_chunk]


def test_optional_reranker_sets_scores_without_downloading_model(monkeypatch):
    class _FakeReranker:
        def predict(self, pairs):
            assert len(pairs) == 2
            return [0.1, 0.9]

    candidates = [
        _chunk(
            "Cotton irrigation should be scheduled during flowering.",
            topic="irrigation",
        ),
        _chunk(
            "Maintain cotton soil moisture during flowering with timely irrigation.",
            topic="irrigation",
        ),
    ]
    service, _ = _retrieval_service(candidates)
    service._reranker = _FakeReranker()
    monkeypatch.setattr(settings, "reranker_enabled", True)

    results = service.retrieve(
        "cotton irrigation",
        crop="cotton",
        top_k=2,
        intent="irrigation",
        rerank=True,
    )

    assert results[0].rerank_score == 0.9
    assert service.reranker_status == "active"


def test_explicit_reranking_loads_when_setting_is_disabled(monkeypatch):
    class _FakeReranker:
        def predict(self, pairs):
            return [0.8]

    candidates = [
        _chunk(
            "Cotton irrigation should be scheduled during flowering.",
            topic="irrigation",
        )
    ]
    service, _ = _retrieval_service(candidates)
    service._reranker = _FakeReranker()
    monkeypatch.setattr(settings, "reranker_enabled", False)

    results = service.retrieve(
        "cotton irrigation",
        crop="cotton",
        top_k=1,
        intent="irrigation",
        rerank=True,
    )

    assert results[0].rerank_score == 0.8
    assert service.reranker_status == "active"


def test_reranker_failure_preserves_pre_rerank_results(monkeypatch):
    class _BrokenReranker:
        def predict(self, pairs):
            raise RuntimeError("model unavailable")

    candidates = [
        _chunk(
            "Cotton irrigation should be scheduled during flowering.",
            topic="irrigation",
        )
    ]
    service, _ = _retrieval_service(candidates)
    service._reranker = _BrokenReranker()
    monkeypatch.setattr(settings, "reranker_enabled", True)

    results = service.retrieve(
        "cotton irrigation",
        crop="cotton",
        top_k=1,
        intent="irrigation",
        rerank=True,
    )

    assert results == candidates
    assert service.reranker_status == "failed"


def test_rice_blast_query_excludes_unrelated_rice_pests():
    candidates = [
        _chunk(
            "Rice stem borer control uses recommended insecticide.",
            topic="pest_management",
            crop="rice",
        ),
        _chunk(
            "Rice blast causes spindle-shaped lesions. Control blast with field sanitation and the recommended fungicide.",
            topic="disease_management",
            crop="rice",
        ),
    ]
    service, _ = _retrieval_service(candidates)

    results = service.retrieve(
        "How to control blast disease in paddy fields?",
        crop="rice",
        top_k=2,
        intents=["disease"],
    )

    assert len(results) == 1
    assert "blast" in results[0].text.lower()


def test_maize_fall_armyworm_query_requires_management_evidence():
    candidates = [
        _chunk(
            "Fall Armyworm infestation is observed in maize whorls.",
            topic="pest_management",
            crop="maize",
        ),
        _chunk(
            "Fall Armyworm in maize: monitor whorls and apply the recommended insecticide for control.",
            topic="pest_management",
            crop="maize",
        ),
    ]
    service, _ = _retrieval_service(candidates)

    results = service.retrieve(
        "How to control Fall Armyworm in maize crop?",
        crop="maize",
        top_k=2,
        intents=["pest"],
    )

    assert len(results) == 1
    assert "insecticide" in results[0].text.lower()


def test_combined_maize_query_covers_pest_and_fertilizer():
    candidates = [
        _chunk(
            "Fall Armyworm in maize: monitor whorls and apply insecticide for control.",
            topic="pest_management",
            crop="maize",
        ),
        _chunk(
            "Apply nitrogen fertilizer and urea to maize during vegetative growth.",
            topic="nutrient_management",
            crop="maize",
        ),
    ]
    service, _ = _retrieval_service(candidates)

    results = service.retrieve(
        "How to control Fall Armyworm and apply fertilizers in maize crop?",
        crop="maize",
        top_k=2,
        intents=["pest", "nutrient_management"],
    )

    assert len(results) == 2
    assert any("armyworm" in result.text.lower() for result in results)
    assert any("fertilizer" in result.text.lower() for result in results)


def test_near_duplicate_chunks_do_not_dominate_results():
    first = _chunk(
        "Fall Armyworm control in maize requires monitoring whorls and applying insecticide.",
        chunk_id="faw-1",
    )
    near_duplicate = _chunk(
        "Fall Armyworm control in maize requires monitoring whorls and applying insecticide. "
        "Monitor.",
        chunk_id="faw-2",
    )
    distinct = _chunk(
        "Maize fertilizer application should split nitrogen between sowing and vegetative growth.",
        topic="nutrient_management",
        chunk_id="fert-1",
    )
    service, _ = _retrieval_service([first, near_duplicate, distinct])

    results = service.retrieve(
        "How to control Fall Armyworm and apply fertilizers in maize crop?",
        crop="maize",
        top_k=3,
        intents=["pest", "nutrient_management"],
    )

    assert len(results) == 2


def test_combined_disease_query_is_ungrounded_when_only_symptoms_are_supported():
    symptoms_only = _chunk(
        "Rice blast symptoms include spindle-shaped lesions on leaves and necks.",
        topic="disease",
        crop="rice",
    )

    assert not LLMService._has_relevant_evidence(
        "What are rice blast symptoms and how can I control blast?",
        [symptoms_only],
        intent="disease",
        crop="rice",
    )


def test_combined_disease_query_can_combine_separate_symptom_and_management_chunks():
    chunks = [
        _chunk(
            "Rice blast symptoms include spindle-shaped lesions on leaves and necks.",
            topic="disease",
            crop="rice",
        ),
        _chunk(
            "For rice blast control, remove infected debris and use the recommended fungicide.",
            topic="disease management",
            crop="rice",
        ),
    ]

    assert LLMService._has_relevant_evidence(
        "What are rice blast symptoms and how can I control blast?",
        chunks,
        intent="disease",
        crop="rice",
    )


def test_ymv_query_expands_to_soybean_whitefly_and_vector_terms():
    expanded = RetrievalService._intent_search_query(
        "How to manage yellow mosaic virus and weeds in soybean?",
        crop="soybean",
        location=None,
        growth_stage=None,
        intent="disease",
    ).lower()

    assert "mymiv" in expanded
    assert "mymv" in expanded
    assert "whitefly" in expanded
    assert "bemisia tabaci" in expanded


def test_aphid_query_expands_to_indexed_sucking_pest_terminology():
    expanded = RetrievalService._intent_search_query(
        "How can aphids be managed in groundnut?",
        crop="groundnut",
        location=None,
        growth_stage=None,
        intent="pest",
    )

    assert "sucking pests" in expanded
    assert "aphids" in expanded


def test_maize_harvest_query_expands_to_indexed_drying_cues():
    expanded = RetrievalService._intent_search_query(
        "How should I dry maize after harvest?",
        crop="maize",
        location=None,
        growth_stage=None,
        intent="harvesting",
    )

    assert "dry cobs" in expanded
    assert "grain moisture" in expanded
    assert "safe storage" in expanded


def test_ymv_disease_retrieval_excludes_blackgram_heading():
    soybean_evidence = _chunk(
        "Soybean yellow mosaic disease (YMD) caused by MYMIV results in "
        "yellow patches on young leaves. Farmers are advised to carry out "
        "seed treatment.",
        crop="soybean",
        chunk_id="soybean-ymv",
    )
    blackgram_evidence = _chunk(
        "Blackgram: YMV-tolerant PU31 variety is recommended for the region.",
        crop="soybean",
        chunk_id="blackgram-ymv",
    )
    service, _ = _retrieval_service([blackgram_evidence, soybean_evidence])

    results = service.retrieve(
        "How to manage yellow mosaic virus in soybean?",
        crop="soybean",
        top_k=2,
        intent="disease",
    )

    assert soybean_evidence in results
    assert blackgram_evidence not in results


def test_multi_intent_retrieval_keeps_ymv_separate_from_weed_evidence():
    disease = _chunk(
        "Soybean yellow mosaic disease (YMD) caused by MYMIV results in "
        "yellow patches on young leaves. Farmers are advised to carry out "
        "seed treatment.",
        crop="soybean",
        chunk_id="soybean-ymv",
    )
    weeds = _chunk(
        "Soybean grassy and broad-leaved weeds are controlled by hand weeding "
        "and intercultivation during the critical competition period.",
        crop="soybean",
        chunk_id="soybean-weeds",
    )
    service, _ = _retrieval_service([weeds, disease])

    results = service.retrieve(
        "How to manage yellow mosaic virus and weed control in soybean?",
        crop="soybean",
        top_k=2,
        intents=["disease", "weed"],
    )

    assert disease in results
    assert weeds in results


def test_rice_retrieval_rejects_groundnut_peg_irrigation_passage():
    groundnut_irrigation = _chunk(
        "Provide supplemental irrigation 20 mm at flowering and peg penetration stage.",
        crop="rice",
        chunk_id="misclassified-groundnut-water",
    )
    rice_irrigation = _chunk(
        "Irrigation should be applied for rice during tillering, flowering, "
        "and grain filling stages.",
        crop="rice",
        chunk_id="rice-water",
    )
    service, _ = _retrieval_service([groundnut_irrigation, rice_irrigation])

    results = service.retrieve(
        "What irrigation does rice need during flowering?",
        crop="rice",
        top_k=2,
        intent="irrigation",
    )

    assert rice_irrigation in results
    assert groundnut_irrigation not in results


def test_maize_nutrient_retrieval_rejects_rice_panicle_guidance():
    rice_nutrients = _chunk(
        "Apply NPK in splits during tillering and panicle initiation.",
        crop="maize",
        chunk_id="misclassified-rice-nutrients",
    )
    maize_nutrients = _chunk(
        "For maize, apply nitrogen fertilizer in split doses before tasseling.",
        crop="maize",
        chunk_id="maize-nutrients",
    )
    service, _ = _retrieval_service([rice_nutrients, maize_nutrients])

    results = service.retrieve(
        "How should NPK be managed for maize?",
        crop="maize",
        top_k=2,
        intent="nutrient_management",
    )

    assert maize_nutrients in results
    assert rice_nutrients not in results


def test_rice_disease_retrieval_rejects_ridge_gourd_even_with_leaf_spot_match():
    ridge_gourd = _chunk(
        "Powdery Mildew in cucurbits use Hexaconazole 5% EC @1 ml/L as Foliar spray at "
        "disease onset. To control leaf spot in ridge gourd, spray 3.5 ml Indofil M-45 in 1 L water.",
        crop="rice",
        page=38,
        chunk_id="rice_production_and_protection_p38_c6_d13a1251",
    )
    rice_blast = _chunk(
        "Rice blast and brown leaf spot should be monitored and managed with field sanitation.",
        crop="rice",
        page=32,
        chunk_id="rice-leaf-spot-valid",
    )
    service, _ = _retrieval_service([ridge_gourd, rice_blast])

    results = service.retrieve(
        "How do I manage leaf spot in rice?",
        crop="rice",
        top_k=2,
        intent="disease",
    )

    assert rice_blast in results
    assert ridge_gourd not in results


def test_cotton_retrieval_rejects_mixed_sesame_section_and_keeps_cotton():
    sesame_heading = _chunk(
        "Sesame\nRecommended varieties include Gujarat Til 1 and Gujarat Til 2.",
        source="cotton_production_and_protection.pdf",
        crop="cotton",
        page=11,
        chunk_id="cotton_production_and_protection_p11_c4_sesame",
    )
    sesame_leaf_spot = _chunk(
        "To manage diseases like Alternaria leaf spot or Phyllody, infected plants "
        "should be removed and, if necessary, Mancozeb 0.2% should be applied.",
        source="cotton_production_and_protection.pdf",
        crop="cotton",
        page=11,
        chunk_id="cotton_production_and_protection_p11_c5_c72ddf73",
    )
    cotton_valid = _chunk(
        "Cotton\nFor cotton leaf spot management, monitor affected leaves and remove severely infected plants.",
        source="cotton_production_and_protection.pdf",
        crop="cotton",
        page=11,
        chunk_id="cotton_production_and_protection_p11_c6_cotton",
    )
    service, _ = _retrieval_service([sesame_heading, sesame_leaf_spot, cotton_valid])

    results = service.retrieve(
        "How do I manage leaf spot in cotton?",
        crop="cotton",
        top_k=3,
        intent="disease",
    )

    assert cotton_valid in results
    assert sesame_leaf_spot not in results


def test_maize_retrieval_rejects_paddy_panicle_context():
    paddy_chunk = _chunk(
        "Paddy crops require irrigation during tillering, panicle initiation, and grain filling.",
        crop="maize",
        page=27,
        chunk_id="maize_production_and_protection_p27_paddy",
    )
    maize_chunk = _chunk(
        "Maize irrigation should be provided during tasseling and silking stages.",
        crop="maize",
        page=27,
        chunk_id="maize_production_and_protection_p27_maize",
    )
    service, _ = _retrieval_service([paddy_chunk, maize_chunk])

    results = service.retrieve(
        "When should I irrigate maize?",
        crop="maize",
        top_k=2,
        intent="irrigation",
    )

    assert maize_chunk in results
    assert paddy_chunk not in results
