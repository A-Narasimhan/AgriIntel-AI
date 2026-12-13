from app.core.schemas import RetrievedChunk
from app.services.llm_service import LLMService
from app.services.query_service import query_service
from app.services.retrieval_service import RetrievalService


def test_groundnut_tikka_seed_treatment_evidence_is_supported():
    chunk = RetrievedChunk(
        text=(
            "Integrated disease management: Seed treatment with Thiram at the rate "
            "of 4.5g per kg of seed will control fungal diseases like Leaf Blight, "
            "Leaf Spot, Seedling Rot, Frog eye spot and Rust."
        ),
        source="groundnut_production_guide.pdf",
        title="ICAR Kharif Agro-Advisory 2025",
        crop="groundnut",
        page=25,
    )
    query = "What causes Tikka leaf spot in groundnut and how is it controlled?"
    service = LLMService()
    assert service._has_relevant_evidence(
        query, [chunk], intent="disease", crop="groundnut", crop_stage="vegetative"
    )
    assert service._validated_evidence_sentences(
        query, chunk, "disease", "groundnut", "vegetative"
    )

    advisory = (
        "Integrated disease management: Seed treatment with Thiram at the rate "
        "of 4.5g per kg of seed will control fungal diseases like Leaf Spot."
    )
    sanitized = service._sanitize_chemical_doses(
        advisory, query, "groundnut", [chunk]
    )
    assert "4.5g per kg" in sanitized
    assert "no actionable dose" not in sanitized


def test_soybean_semilooper_aliases_are_detected():
    query = (
        "How should semiloopers and defoliating caterpillars be managed in soybean?"
    )
    crop, intent, stage = query_service.extract_context(query, explicit_crop="soybean")
    assert crop == "soybean"
    assert intent == "pest"
    assert "semilooper" in RetrievalService._named_pest_terms(query)
    assert "defoliating caterpillar" in RetrievalService._named_pest_terms(query)


def test_soybean_defoliator_passage_is_supported():
    chunk = RetrievedChunk(
        text=(
            "Defoliators (Green semilooper, Tobacco caterpillar and gram pod borer): "
            "can be managed by application of Spinetoram 12 SC @ 450 ml per ha."
        ),
        source="soybean_management_advisory.pdf",
        title="ICAR Kharif Agro-Advisory 2025",
        crop="soybean",
        page=24,
    )
    query = (
        "How should semiloopers and defoliating caterpillars be managed in soybean?"
    )
    assert LLMService._has_relevant_evidence(
        query, [chunk], intent="pest", crop="soybean", crop_stage="vegetative"
    )
    assert LLMService._validated_evidence_sentences(
        query, chunk, "pest", "soybean", "vegetative"
    )
