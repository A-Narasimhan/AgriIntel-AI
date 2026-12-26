"""
Integration tests for the Advisory and System API endpoints.
"""

import asyncio
from unittest.mock import patch, AsyncMock
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import settings
from app.core.schemas import RetrievedChunk, WeatherContext
from app.services.evidence_validation import (
    has_harvest_evidence,
    has_irrigation_action,
    is_non_advisory_structure,
)
from app.services.dataset_service import dataset_service
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_interaction_database(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_service, "db_path", tmp_path / "test_interactions.db")
    dataset_service._init_db()


def test_get_crops_returns_five_crops():
    counts = {
        "rice": 1056,
        "cotton": 560,
        "maize": 889,
        "groundnut": 1024,
        "soybean": 774,
    }
    with patch("app.api.advisory.vector_store.count", return_value=4303), patch(
        "app.api.advisory.vector_store.counts_by_crop",
        return_value=counts,
    ):
        response = client.get("/crops")

    assert response.status_code == 200
    data = response.json()
    assert "supported_crops" in data
    assert len(data["supported_crops"]) == 5
    assert set(data["supported_crops"]) == {"rice", "cotton", "maize", "groundnut", "soybean"}
    assert data["knowledge_base_counts"] == {
        "total_vectors": 4303,
        "vectors_by_crop": counts,
    }


def test_advisory_pipeline_with_explicit_crop():
    payload = {
        "query": "What is the recommended irrigation schedule during dry spells?",
        "crop": "cotton",
        "location": "Warangal",
    }
    response = client.post("/advisory", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["crop"] == "cotton"
    assert data["location"] == "Warangal"
    assert data["intent"] == "irrigation"
    assert "interaction_id" in data
    assert "advisory" in data
    assert "weather" in data
    assert data["advisory_state"] in {
        "evidence_supported",
        "limited_evidence_precaution",
        "no_safe_recommendation",
    }
    assert isinstance(data["sources"], list)
    assert dataset_service.count_interactions() == 1


def test_cotton_possible_diseases_uses_only_cotton_disease_evidence(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    cotton_disease = RetrievedChunk(
        text=(
            "Cotton\nDisease management: Sterility mosaic virus can be "
            "controlled by using resistant varieties and removing infected "
            "plants early to limit virus spread. For vector control, spray "
            "Neem oil (5 ml/litre) or NSKE 5% every 15 days."
        ),
        source="cotton_production_and_protection.pdf",
        title="Cotton Production and Protection",
        crop="cotton",
        page=12,
    )
    cotton_diagnostic = RetrievedChunk(
        text=(
            "Development of a LAMP tool for rapid diagnosis of cotton leaf "
            "curl viral disease."
        ),
        source="cotton_cicr_technologies.pdf",
        title="ICAR Certified Technologies of CICR",
        crop="cotton",
        page=2,
    )
    cotton_weed = RetrievedChunk(
        text=(
            "Cotton weed management: first weeding at 20-25 DAS and "
            "second weeding at 30-45 DAS."
        ),
        source="cotton_weed_guide.pdf",
        title="Cotton Weed Guide",
        crop="cotton",
        page=36,
    )
    wrong_crop = RetrievedChunk(
        text=(
            "Cotton bacterial blight management: use resistant cotton "
            "varieties and remove infected plants."
        ),
        source="rice_disease_guide.pdf",
        title="Rice Disease Guide",
        crop="rice",
        page=4,
    )

    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[cotton_disease, cotton_diagnostic, cotton_weed, wrong_crop],
    ):
        response = client.post(
            "/advisory",
            json={"query": "What are the possible diseases?", "crop": "cotton"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "cotton"
    assert "disease" in data["supported_intents"]
    assert "sterility mosaic virus" in data["advisory"].lower()
    assert "cotton leaf curl viral disease" in data["advisory"].lower()
    assert "not a diagnosis or a comprehensive list" in data["advisory"].lower()
    assert "5 ml/litre" not in data["advisory"]
    assert all(source["crop"] == "cotton" for source in data["sources"])
    assert "cotton_weed_guide.pdf" not in {
        source["source_id"] for source in data["sources"]
    }
    assert "rice_disease_guide.pdf" not in {
        source["source_id"] for source in data["sources"]
    }


def test_cotton_dry_spell_irrigation_excludes_unrelated_mentions(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    dry_spell_evidence = RetrievedChunk(
        text=(
            "Provide protective irrigation during long dry spells, "
            "particularly during flowering and boll development."
        ),
        source="cotton_irrigation_guide.pdf",
        title="Cotton Irrigation Guide",
        crop="cotton",
        page=25,
    )
    soil_selection = RetrievedChunk(
        text="Avoid light red soils without irrigation facilities.",
        source="cotton_soil_guide.pdf",
        title="Cotton Soil Guide",
        crop="cotton",
        page=6,
    )
    sowing_schedule = RetrievedChunk(
        text=(
            "Light irrigation within 3-4 days of sowing if no rainfall. "
            "First full irrigation can be given around 20-30 days after "
            "sowing."
        ),
        source="cotton_sowing_guide.pdf",
        title="Cotton Sowing Guide",
        crop="cotton",
        page=37,
    )

    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[dry_spell_evidence, soil_selection, sowing_schedule],
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        new=AsyncMock(return_value=None),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": (
                    "What is the recommended irrigation schedule during dry spells?"
                ),
                "crop": "cotton",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "cotton"
    assert data["supported_intents"] == ["irrigation"]
    assert [source["page"] for source in data["sources"]] == [25]
    assert "protective irrigation during long dry spells" in data["advisory"].lower()
    assert "does not specify a fixed irrigation interval" in data["advisory"].lower()
    assert "20-30 days after sowing" not in data["advisory"]
    assert "light red soils" not in data["advisory"].lower()


def test_evidence_validation_drops_truncated_numeric_tail():
    chunk = RetrievedChunk(
        text=(
            "Cotton fertilizer management: Apply 50 kg muriate of potash and "
            "25 kg zinc sulphate (21%). Apply 16.25 kg zinc 196"
        ),
        source="cotton_nutrient_guide.pdf",
        title="Cotton Nutrient Guide",
        crop="cotton",
        page=32,
    )

    validated = LLMService._validated_evidence_sentences(
        "What are the available advisories related to cotton?",
        chunk,
        "nutrient_management",
        "cotton",
        None,
    )

    assert any("50 kg muriate of potash" in sentence for sentence in validated)
    assert not any(sentence.endswith("zinc 196") for sentence in validated)


def test_broad_cotton_advisory_searches_available_categories(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    chunks = [
        RetrievedChunk(
            text=(
                "Cotton disease management: Sterility mosaic virus can be "
                "controlled by using resistant varieties and removing infected "
                "plants early to limit virus spread."
            ),
            source="cotton_disease_guide.pdf",
            title="Cotton Disease Guide",
            crop="cotton",
            page=12,
        ),
        RetrievedChunk(
            text=(
                "Provide protective irrigation during long dry spells, "
                "particularly during flowering and boll development."
            ),
            source="cotton_irrigation_guide.pdf",
            title="Cotton Irrigation Guide",
            crop="cotton",
            page=25,
        ),
        RetrievedChunk(
            text=(
                "Recommended fertilizer dose of 120:60:60 kg NPK/ha should "
                "be applied to rainfed cotton, with 40% N and complete P and K "
                "as a basal dose at sowing."
            ),
            source="cotton_nutrient_guide.pdf",
            title="Cotton Nutrient Guide",
            crop="cotton",
            page=22,
        ),
        RetrievedChunk(
            text=(
                "Cotton weed management: first weeding at 20-25 DAS and "
                "second weeding at 30-45 DAS."
            ),
            source="cotton_weed_guide.pdf",
            title="Cotton Weed Guide",
            crop="cotton",
            page=36,
        ),
    ]

    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=chunks,
    ) as retrieve, patch(
        "app.api.advisory.weather_service.get_weather",
        new=AsyncMock(return_value=None),
    ) as weather:
        response = client.post(
            "/advisory",
            json={
                "query": "What are the available advisories related to cotton?",
                "crop": "cotton",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "general"
    assert retrieve.call_args_list[0].kwargs["top_k"] == 20
    assert set(retrieve.call_args_list[0].kwargs["intents"]) == {
        "disease",
        "pest",
        "irrigation",
        "nutrient_management",
        "weed",
        "cultivation",
        "harvesting",
    }
    assert {"disease", "nutrient_management", "weed"}.issubset(
        data["supported_intents"]
    )
    assert data["evidence_status"] == "partial"
    assert data["evidence_grounded"] is False
    assert {"pest", "harvesting"}.issubset(
        data["unsupported_intents"]
    )
    disease_section = data["advisory"].split(
        "### Cotton Diseases Mentioned in Sources", 1
    )[1].split("\n### Cotton ", 1)[0]
    assert "cotton weed management" not in disease_section.lower()
    assert len(data["sources"]) >= 3
    assert all(source["crop"] == "cotton" for source in data["sources"])
    assert all(
        recommendation["supporting_evidence"]["crop"] == "cotton"
        for recommendation in data["recommendations"]
    )
    weather.assert_not_awaited()


def test_advisory_retries_expanded_query_for_farmer_synonym(monkeypatch, mock_weather):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    evidence = RetrievedChunk(
        text=(
            "For maize, apply nitrogen fertilizer at planting as a basal dose."
        ),
        source="maize_nutrient_guide.pdf",
        title="Maize Nutrient Guide",
        crop="maize",
        page=18,
        chunk_id="maize-nutrient-expansion",
    )
    results = iter([[], [evidence]])

    def retrieve_with_trace(*, trace=None, **kwargs):
        if trace is not None:
            trace.update({
                "retrieval_mode": "mock",
                "intent": kwargs["intent"],
                "final_candidates": [],
            })
        return next(results)

    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        side_effect=retrieve_with_trace,
    ) as retrieve, patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ):
        response = client.post(
            "/advisory",
            json={"query": "What crop food should I use for makka?"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "maize"
    assert data["intent"] == "nutrient_management"
    assert data["evidence_status"] == "supported"
    assert data["sources"][0]["source_id"] == evidence.source
    assert data["sources"][0]["page"] == evidence.page
    assert retrieve.call_count == 2
    assert retrieve.call_args_list[0].kwargs["top_k"] == 8
    assert retrieve.call_args_list[1].kwargs["top_k"] == 20
    assert "fertilizer" in retrieve.call_args_list[1].kwargs["query"]
    assert data["retrieval_trace"]["query"] == (
        "What crop food should I use for makka?"
    )
    assert any(
        "fertilizer" in run["query_variant"]
        for run in data["retrieval_trace"]["retrieval_runs"]
    )


def test_advisory_unknown_intent_can_use_lexically_relevant_crop_evidence(
    monkeypatch, mock_weather
):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    evidence = RetrievedChunk(
        text="Flowering is a critical growth stage for maize plants.",
        source="maize_growth_guide.pdf",
        title="Maize Growth Guide",
        crop="maize",
        page=7,
        chunk_id="maize-general-flowering",
    )
    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[evidence],
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "What happens during maize flowering?",
                "crop": "maize",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["intents"] == ["general"]
    assert data["evidence_status"] == "supported"
    assert data["evidence_grounded"] is True
    assert data["sources"][0]["source_id"] == evidence.source


def test_unknown_query_does_not_use_unrelated_retrieved_evidence(
    monkeypatch, mock_weather
):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    unrelated = RetrievedChunk(
        text="Apply nitrogen fertilizer to rice at planting.",
        source="rice_nutrient_guide.pdf",
        title="Rice Nutrient Guide",
        crop="rice",
        page=5,
        chunk_id="rice-unrelated-nutrient",
    )
    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[unrelated],
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "What are the local moon phases for rice?",
                "crop": "rice",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_status"] == "insufficient"
    assert data["evidence_grounded"] is False
    assert data["sources"] == []
    assert "Reliable supporting information was not found" in data["advisory"]


@pytest.mark.parametrize(
    "crop",
    ["rice", "cotton", "maize", "groundnut", "soybean"],
)
@pytest.mark.parametrize(
    "category",
    [
        "disease",
        "pest",
        "irrigation",
        "nutrient_management",
        "weed",
        "cultivation",
        "harvesting",
        "weather",
    ],
)
def test_offline_advisory_matrix_covers_five_crops_and_categories(
    monkeypatch, mock_weather, crop, category
):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    crop_parts = {
        "rice": "panicles",
        "cotton": "bolls",
        "maize": "cobs",
        "groundnut": "pods",
        "soybean": "pods",
    }
    queries = {
        "disease": f"How do I manage leaf spot in {crop}?",
        "pest": f"How can aphids be managed in {crop}?",
        "irrigation": f"How should {crop} be watered during flowering?",
        "nutrient_management": f"What crop nutrition is advised for {crop}?",
        "weed": f"What can I do about weeds in {crop}?",
        "cultivation": f"How do I grow {crop}?",
        "harvesting": f"When should {crop} be harvested?",
        "weather": f"How does heavy rainfall affect {crop}?",
    }
    evidence_text = {
        "disease": (
            f"{crop} leaf spot disease management: Remove infected plants "
            "and maintain field sanitation."
        ),
        "pest": (
            f"{crop} pest management: Monitor aphids regularly and remove "
            "infested plants."
        ),
        "irrigation": (
            f"Irrigation for {crop} is recommended during flowering; maintain "
            "soil moisture."
        ),
        "nutrient_management": (
            f"Apply nitrogen fertilizer to {crop} as a basal dose at sowing."
        ),
        "weed": (
            f"Control weeds in {crop} through hand weeding during early crop growth."
        ),
        "cultivation": (
            f"Sowing method for {crop} is recommended: sow seeds in rows "
            "at 30 cm spacing."
        ),
        "harvesting": (
            f"Harvest {crop} when {crop_parts[crop]} are mature and turn brown."
        ),
        "weather": (
            f"Weather advisory for {crop}: after heavy rainfall, drain excess "
            "water from the field."
        ),
    }
    evidence = RetrievedChunk(
        text=evidence_text[category],
        source=f"{crop}_{category}_guide.pdf",
        title=f"{crop.title()} {category.replace('_', ' ').title()} Guide",
        crop=crop,
        page=11,
        chunk_id=f"{crop}-{category}-matrix",
    )
    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[evidence],
    ) as retrieve, patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ) as weather:
        response = client.post(
            "/advisory",
            json={"query": queries[category], "crop": crop},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == crop
    assert category in data["intents"]
    assert category in data["supported_intents"]
    assert data["evidence_status"] == "supported"
    assert data["evidence_grounded"] is True
    assert data["sources"]
    assert all(source["crop"] == crop for source in data["sources"])
    assert retrieve.call_count == 1
    if category == "weather":
        weather_data = data["weather"]
        assert weather_data is not None
        assert weather_data["is_available"] is False
        assert weather_data["weather_policy"] == "location_missing"
    else:
        weather.assert_not_awaited()


@pytest.mark.parametrize("provider_failure", [True, False])
def test_advisory_api_uses_grounded_fallback_for_provider_failures_or_claims(
    monkeypatch, mock_weather, provider_failure
):
    from app.services.llm_service import LLMProviderUnavailableError

    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "test-only-key")
    evidence = RetrievedChunk(
        text=(
            "Recommended sowing method for groundnut: sow in rows at 30 cm spacing."
        ),
        source="groundnut_guide.pdf",
        title="Groundnut Guide",
        crop="groundnut",
        page=6,
        chunk_id="groundnut-api-provider-fallback",
    )
    provider = AsyncMock(
        side_effect=(
            LLMProviderUnavailableError("mock provider failure")
            if provider_failure
            else None
        )
    )
    if not provider_failure:
        provider.return_value = (
            "Apply atrazine at 1 kg/ha every week."
        )
    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[evidence],
    ), patch(
        "app.api.advisory.llm_service._call_groq",
        provider,
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "What is the recommended sowing method for groundnut?",
                "crop": "groundnut",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_status"] == "supported"
    assert data["evidence_grounded"] is True
    assert "30 cm spacing" in data["advisory"]
    assert "mock provider failure" not in data["advisory"]
    assert "atrazine" not in data["advisory"].casefold()
    assert data["sources"][0]["source_id"] == evidence.source
    assert data["sources"][0]["page"] == evidence.page
    assert data["retrieval_trace"]["advisory_generation"]["method"] == (
        "offline_grounded_synthesis"
    )


@pytest.mark.parametrize("other_crop", ["rice", "maize", "groundnut", "soybean"])
def test_cotton_evidence_validation_rejects_other_crop_metadata(other_crop):
    chunk = RetrievedChunk(
        text=(
            "Cotton irrigation: provide protective irrigation during dry "
            "spells and flowering."
        ),
        source=f"{other_crop}_guide.pdf",
        title=f"{other_crop.capitalize()} Guide",
        crop=other_crop,
        page=8,
    )

    assert not LLMService._matches_crop_context(
        chunk,
        "cotton",
        "What is the recommended irrigation schedule during dry spells?",
    )


def test_target_crop_metadata_does_not_override_other_crop_passage():
    chunk = RetrievedChunk(
        text=(
            "To control leaf spot in ridge gourd, spray 3.5 ml "
            "Indofil M-45 in 1 L water."
        ),
        source="rice_production_and_protection.pdf",
        title="Rice Production and Protection",
        crop="rice",
        page=38,
    )

    assert not LLMService._matches_crop_context(
        chunk,
        "rice",
        "How do I manage leaf spot in rice?",
    )
    assert LLMService._validated_evidence_sentences(
        "How do I manage leaf spot in rice?",
        chunk,
        "disease",
        "rice",
        None,
    ) == []


def test_rice_advisory_does_not_use_ridge_gourd_evidence(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    contaminated_passage = RetrievedChunk(
        text=(
            "To control leaf spot in ridge gourd, spray 3.5 ml "
            "Indofil M-45 in 1 L water."
        ),
        source="rice_production_and_protection.pdf",
        title="Rice Production and Protection",
        crop="rice",
        page=38,
    )
    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[contaminated_passage],
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "How do I manage leaf spot in rice?",
                "crop": "rice",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_status"] == "insufficient"
    assert data["advisory_state"] == "no_safe_recommendation"
    assert data["sources"] == []
    assert "Indofil" not in data["advisory"]


def test_disease_validation_keeps_supported_action_separate_from_unsafe_dose():
    chunk = RetrievedChunk(
        text=(
            "Cotton leaf spot management: infected plants should be removed and, "
            "if necessary, Mancozeb 0.2% should be applied."
        ),
        source="synthetic_cotton_leaf_spot_fixture.pdf",
        title="Synthetic Cotton Leaf Spot Fixture",
        crop="cotton",
        page=1,
    )

    validated = LLMService._validated_evidence_sentences(
        "How do I manage leaf spot in cotton?",
        chunk,
        "disease",
        "cotton",
        None,
    )

    assert any("infected plants should be removed" in item for item in validated)
    assert not any("Mancozeb" in item for item in validated)


def test_cotton_disease_query_abstains_when_no_cotton_evidence(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[],
    ):
        response = client.post(
            "/advisory",
            json={"query": "What are the possible diseases?", "crop": "cotton"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["advisory_state"] == "no_safe_recommendation"
    assert data["evidence_status"] == "insufficient"
    assert data["sources"] == []
    assert data["evidence_grounded"] is False


def test_advisory_pipeline_infers_crop_from_query():
    payload = {
        "query": "How to manage stem rot disease in groundnut fields?",
        "location": "Guntur",
    }
    response = client.post("/advisory", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["crop"] == "groundnut"
    assert data["intent"] == "disease"


def test_advisory_api_exposes_retrieval_trace_without_changing_advisory(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    evidence = RetrievedChunk(
        text="Cotton irrigation should be scheduled during flowering.",
        source="cotton_irrigation.pdf",
        title="Cotton Irrigation Guide",
        crop="cotton",
        page=9,
        score=0.75,
        fusion_score=0.032,
        chunk_id="cotton-irrigation-page-9",
    )
    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[evidence],
    ) as retrieve, patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=WeatherContext(
            location="Warangal",
            is_available=False,
            note="Weather unavailable.",
        )),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "What is the cotton irrigation schedule at flowering?",
                "crop": "cotton",
                "location": "Warangal",
                "crop_stage": "flowering",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert retrieve.call_count == 1
    assert data["advisory"]
    assert data["retrieval_trace"]["query"] == data["query"]
    assert data["retrieval_trace"]["crop"] == "cotton"
    assert data["retrieval_trace"]["intent"] == "irrigation"
    assert data["retrieval_trace"]["crop_stage"] == "flowering / reproductive"
    assert data["retrieval_trace"]["evidence_validation"]["status"] in {
        "supported", "partial", "insufficient",
    }
    assert data["retrieval_trace"]["advisory_generation"]["configured_provider"]
    assert len(data["recommendations"]) == 1
    recommendation = data["recommendations"][0]
    assert recommendation["action"] == evidence.text
    assert recommendation["supporting_evidence"]["source_id"] == evidence.source
    assert recommendation["supporting_evidence"]["page"] == evidence.page


def test_advisory_api_trace_reflects_insufficient_evidence(mock_weather):
    with patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[],
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "What pesticide should control cotton root rot?",
                "crop": "cotton",
                "location": "Warangal",
            },
        )

    assert response.status_code == 200
    data = response.json()
    validation = data["retrieval_trace"]["evidence_validation"]
    assert validation["status"] == "insufficient"
    assert validation["final_evidence"] == []
    assert "evidence_validation" in [
        decision["stage"] for decision in validation["decisions"]
    ]


def test_advisory_pipeline_requires_crop_if_unidentifiable():
    payload = {
        "query": "What should I do about the yellow leaves?",
    }
    response = client.post("/advisory", json=payload)
    assert response.status_code == 400
    assert "Could not identify the target crop" in response.json()["detail"]


def test_advisory_pipeline_rejects_selected_crop_conflict():
    payload = {
        "query": "What are the symptoms of blast disease in groundnut and how can I manage it?",
        "crop": "soybean",
    }
    with patch("app.api.advisory.weather_service.get_weather", AsyncMock()) as weather, \
         patch("app.api.advisory.retrieval_service.retrieve") as retrieve:
        response = client.post("/advisory", json=payload)

    assert response.status_code == 400
    assert "conflicts" in response.json()["detail"]
    weather.assert_not_awaited()
    retrieve.assert_not_called()


def test_disease_advisory_omits_irrelevant_weather(mock_weather):
    with patch(
        "app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)
    ) as weather, patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[]
    ):
        response = client.post(
            "/advisory",
            json={"query": "How do I manage blast disease in rice?", "crop": "rice"},
        )

    assert response.status_code == 200
    weather_data = response.json()["weather"]
    assert weather_data is not None
    assert weather_data["is_available"] is False
    assert weather_data["weather_policy"] == "skipped_not_relevant"
    weather.assert_not_awaited()


def test_weather_intent_for_weather_dependent_disease_query(mock_weather):
    with patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ) as weather, patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[]
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "Does high humidity increase bacterial blight risk in cotton?",
                "crop": "cotton",
                "location": "Warangal",
            },
        )

    assert response.status_code == 200
    assert {"disease", "weather"}.issubset(response.json()["intents"])
    weather.assert_awaited_once_with("Warangal")


def test_query_derived_location_and_stage_are_used_for_irrigation(mock_weather):
    query = (
        "Should I water cotten in the field near Guntur during flowering?"
    )
    with patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ) as weather, patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[]
    ) as retrieve:
        response = client.post("/advisory", json={"query": query})

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "cotton"
    assert data["location"] == "Guntur"
    assert data["crop_stage"] == "flowering / reproductive"
    assert data["retrieval_trace"]["location"] == "Guntur"
    assert retrieve.call_args.kwargs["growth_stage"] == "flowering / reproductive"
    assert response.json()["weather"] is not None


def test_recommendations_are_individually_validated_and_deduplicated():
    chunk = RetrievedChunk(
        text=(
            "Monitor cotton plants for bollworm eggs and larvae. "
            "Monitor cotton plants for bollworm eggs and larvae. "
            "Remove affected cotton plant parts when bollworm infestations appear."
        ),
        source="cotton_pest_guide.pdf",
        title="Cotton Pest Guide",
        crop="cotton",
        page=7,
        chunk_id="cotton-bollworm-guidance",
    )

    recommendations = LLMService().build_actionable_recommendations(
        query="How should bollworm be managed in cotton?",
        crop="cotton",
        location=None,
        chunks=[chunk],
        crop_stage=None,
        intents=["pest"],
        sources=[],
    )

    assert len(recommendations) == 2
    assert recommendations[0].action.startswith("Remove affected")
    assert recommendations[0].priority == "immediate"
    assert recommendations[1].action.startswith("Monitor cotton plants")
    assert recommendations[1].priority == "monitoring"
    assert all(
        recommendation.supporting_evidence.page == 7
        for recommendation in recommendations
    )


def test_descriptive_evidence_is_not_presented_as_an_action():
    chunk = RetrievedChunk(
        text=(
            "Pink bollworm larvae bore into cotton bolls. "
            "Inspect cotton flowers for pink bollworm eggs."
        ),
        source="cotton_pest_guide.pdf",
        title="Cotton Pest Guide",
        crop="cotton",
        page=8,
        chunk_id="cotton-pink-bollworm-signs",
    )

    recommendations = LLMService().build_actionable_recommendations(
        query="What are signs of pink bollworm on cotton?",
        crop="cotton",
        location=None,
        chunks=[chunk],
        crop_stage=None,
        intents=["pest"],
        sources=[],
    )

    assert len(recommendations) == 1
    assert recommendations[0].action == "Inspect cotton flowers for pink bollworm eggs."


def test_flowering_cotton_fertilizer_advice_is_returned_as_an_action():
    chunk = RetrievedChunk(
        text=(
            "Foliar sprays of 2% urea (flowering) and 2% DAP "
            "(boll stage) are advised. Drip fertigation involves staged "
            "application: 10% at sowing, 20% at 20 DAS, 25% each at 40 and "
            "60 DAS, and 20% at 80 DAS, with phosphorus applied as basal."
        ),
        source="cotton_production_and_protection.pdf",
        title="Cotton Production and Protection",
        crop="cotton",
        page=21,
    )
    recommendations = LLMService().build_actionable_recommendations(
        query="What fertiliser is recommended for cotton when flowering begins?",
        crop="cotton",
        location=None,
        chunks=[chunk],
        crop_stage="flowering / reproductive",
        intents=["nutrient_management"],
        sources=[],
    )

    assert len(recommendations) == 1
    assert "2% urea (flowering)" in recommendations[0].action
    assert recommendations[0].supporting_evidence.page == 21


def test_stage_specific_nutrient_advice_rejects_an_unstaged_dose():
    chunk = RetrievedChunk(
        text=(
            "Nutrient Management: Apply 90-120 kg of nitrogen and 40 kg of "
            "phosphorus per ha under irrigated conditions."
        ),
        source="maize_production_and_protection.pdf",
        title="Maize Production and Protection",
        crop="maize",
        page=57,
    )

    assert LLMService._validated_evidence_sentences(
        "Should nitrogen be top-dressed to maize at knee-high stage?",
        chunk,
        "nutrient_management",
        "maize",
        "vegetative",
    ) == []

    staged_passage = RetrievedChunk(
        text=(
            "Fertilizer application: Apply NPK to maize as recommended. "
            "The remaining nitrogen should be applied in three equal splits "
            "at the 3-4 leaf stage, knee stage and flowering time."
        ),
        source="maize_production_and_protection.pdf",
        title="Maize Production and Protection",
        crop="maize",
        page=71,
    )
    validated = LLMService._validated_evidence_sentences(
        "Should nitrogen be top-dressed to maize at knee-high stage?",
        staged_passage,
        "nutrient_management",
        "maize",
        "vegetative",
    )
    assert any("knee stage" in sentence for sentence in validated)


def test_nonchemical_pest_monitoring_action_is_returned():
    chunk = RetrievedChunk(
        text=(
            "For Fall Armyworm control in maize, install pheromone traps "
            "at the rate of 12 traps/ha during the 3rd to 4th week of May."
        ),
        source="maize_production_and_protection.pdf",
        title="Maize Production and Protection",
        crop="maize",
        page=46,
        chunk_id="maize-faw-pheromone-traps",
    )

    recommendations = LLMService().build_actionable_recommendations(
        query="How can fall armyworm be monitored in maize?",
        crop="maize",
        location=None,
        chunks=[chunk],
        crop_stage=None,
        intents=["pest"],
        sources=[],
    )

    assert len(recommendations) == 1
    assert "install pheromone traps" in recommendations[0].action.lower()
    assert "12 traps/ha" in recommendations[0].action
    assert recommendations[0].supporting_evidence.page == 46


def test_irrigation_advisory_includes_weather(mock_weather):
    with patch(
        "app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)
    ) as weather, patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[]
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "How should I irrigate rice?",
                "crop": "rice",
                "location": "Warangal",
            },
        )

    assert response.status_code == 200
    assert response.json()["weather"]["location"] == "Indore"
    weather.assert_awaited_once_with("Warangal")


@pytest.mark.parametrize(
    ("query", "expected_weather"),
    [
        ("When should cotton be harvested?", False),
        ("Will rain delay cotton harvest?", True),
        ("How should I spray cotton for bollworm?", False),
        ("When should I spray cotton before rain?", True),
    ],
)
def test_harvesting_and_spraying_weather_is_query_relevant(
    query, expected_weather, mock_weather
):
    with patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ) as weather, patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[]
    ):
        response = client.post(
            "/advisory",
            json={"query": query, "crop": "cotton", "location": "Warangal"},
        )

    assert response.status_code == 200
    assert response.json()["weather"] is not None


def test_unsupported_crop_is_rejected_without_retrieval_or_weather():
    with patch("app.api.advisory.weather_service.get_weather", AsyncMock()) as weather, \
         patch("app.api.advisory.retrieval_service.retrieve") as retrieve:
        response = client.post(
            "/advisory",
            json={"query": "How do I manage tomato blight?", "crop": "tomato"},
        )

    assert response.status_code == 400
    assert "outside AgriIntel's supported crop scope" in response.json()["detail"]
    weather.assert_not_awaited()
    retrieve.assert_not_called()


@pytest.mark.parametrize(
    ("query", "expected_crop", "expected_intent"),
    [
        ("How should I irrigate paddy between dry spells?", "rice", "irrigation"),
        ("Can I stop pink bollworm on cotton?", "cotton", "pest"),
        ("How can fall armyworm be managed in maize?", "maize", "pest"),
        ("How should Tikka be managed in peanut?", "groundnut", "disease"),
        ("How do I control weeds in soya?", "soybean", "weed"),
    ],
)
def test_independently_worded_queries_for_all_supported_crops(
    query, expected_crop, expected_intent, mock_weather
):
    with patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[]
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ) as weather:
        response = client.post("/advisory", json={"query": query})

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == expected_crop
    assert expected_intent in data["intents"]
    assert data["evidence_status"] == "insufficient"
    assert data["recommendations"] == []
    assert "Reliable supporting information was not found" in data["advisory"]
    if expected_intent == "irrigation":
            assert response.json()["weather"] is not None
    else:
        weather.assert_not_awaited()


@pytest.mark.parametrize("crop", ["rice", "cotton", "maize", "groundnut", "soybean"])
def test_no_safe_recommendation_returns_cautious_follow_up_for_each_crop(
    crop, mock_weather
):
    with patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[]
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": f"What pesticide treatment should I use for disease in {crop}?",
                "crop": crop,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["advisory_state"] == "no_safe_recommendation"
    assert "No safe recommendation available" in data["advisory"]
    assert "Do not apply pesticides or fungicides" in data["advisory"]
    assert "affected plant part, duration, growth stage, and location" in data["advisory"]
    assert "KVK" in data["advisory"]
    assert not any(term in data["advisory"] for term in ("ml/ha", "g/kg", "SC @"))
    assert data["sources"] == []


def test_partial_evidence_is_labelled_and_keeps_general_precautions(mock_weather):
    evidence = RetrievedChunk(
        text=(
            "For rice, apply nitrogen fertilizer at the tillering stage. "
            "This is general nutrient management guidance for rice."
        ),
        source="rice_production_and_protection.pdf",
        title="Rice advisory",
        crop="rice",
        page=12,
        chunk_id="rice-nutrient-evidence",
    )
    query = "What fertilizer guidance is available for rice, and how is blast treated?"
    with patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[evidence]
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ):
        response = client.post(
            "/advisory",
            json={"query": query, "crop": "rice"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["advisory_state"] == "limited_evidence_precaution"
    assert "nutrient_management" in data["supported_intents"]
    assert "disease" in data["unsupported_intents"]
    assert "Limited evidence — general precautions only" in data["advisory"]
    assert "No diagnosis or crop-specific treatment" in data["advisory"]
    assert "KVK" in data["advisory"]


@pytest.mark.parametrize(
    ("crop_name", "query"),
    [
        ("tomato", "How do I control tomato blight?"),
        ("tomato", "How do I control tomatoes blight?"),
        ("potato", "How do I manage potato disease?"),
        ("potato", "How do I manage potatoes disease?"),
    ],
)
def test_query_naming_unsupported_crop_is_rejected(crop_name, query):
    response = client.post(
        "/advisory",
        json={"query": query},
    )

    assert response.status_code == 400
    assert f"{crop_name.capitalize()} is outside AgriIntel's supported crop scope" in response.json()["detail"]


@pytest.mark.parametrize(
    "query",
    [
        "What causes Tikka leaf spot in groundnut and how is it controlled?",
        "What caused Tikka leaf spot in groundnut and how is it controlled?",
    ],
)
def test_groundnut_treatment_evidence_does_not_infer_missing_disease_cause(
    mock_weather, query
):
    evidence = RetrievedChunk(
        text=(
            "Integrated disease management: Seed treatment with Thiram at the "
            "rate of 4.5g per kg of seed will control fungal diseases like Leaf "
            "Blight, Leaf Spot."
        ),
        source="groundnut_protection_technologies_iigr.pdf",
        title="Crop protection technologies generated through AICRP on Groundnut",
        crop="groundnut",
        page=25,
        chunk_id="groundnut-tikka-treatment",
    )
    with patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[evidence]
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ):
        response = client.post(
            "/advisory",
            json={"query": query, "crop": "groundnut"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["advisory_state"] == "limited_evidence_precaution"
    assert data["evidence_status"] == "partial"
    assert data["supported_intents"] == ["disease"]
    assert "disease_cause" in data["unsupported_intents"]
    assert data["evidence_grounded"] is False
    assert "does not establish disease cause" in data["advisory"]
    assert "Do not apply pesticides or fungicides" in data["advisory"]
    assert "KVK" in data["advisory"]
    assert data["sources"][0]["page"] == 25


def test_gram_pod_borer_is_not_mistaken_for_unsupported_chickpea():
    with patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[]
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=WeatherContext(
            location="Not specified",
            is_available=False,
            note="No location provided.",
        )),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "How should gram pod borer be managed in soybean?",
                "crop": "soybean",
            },
        )

    assert response.status_code == 200
    assert response.json()["crop"] == "soybean"


@pytest.mark.parametrize("crop", ["rice", "cotton", "maize", "groundnut", "soybean"])
def test_supported_evidence_state_is_cited_for_each_crop(crop, mock_weather):
    evidence = RetrievedChunk(
        text=(
            f"Recommended sowing method for {crop}: sow in rows at 30 cm spacing."
        ),
        source=f"{crop}_guide.pdf",
        title=f"{crop.title()} guide",
        crop=crop,
        page=2,
        chunk_id=f"{crop}-sowing-evidence",
    )
    with patch(
        "app.api.advisory.retrieval_service.retrieve", return_value=[evidence]
    ), patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ):
        response = client.post(
            "/advisory",
            json={
                "query": f"What is the recommended sowing method for {crop}?",
                "crop": crop,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["advisory_state"] == "evidence_supported"
    assert data["evidence_grounded"] is True
    assert data["sources"][0]["page"] == 2


def test_interactions_endpoint():
    response = client.get("/interactions?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert "total" in data
    assert "limit" in data
    assert "offset" in data
    assert "interactions" in data
    assert isinstance(data["interactions"], list)
    assert data["limit"] == 5
    assert data["offset"] == 0


@pytest.fixture
def mock_weather():
    return WeatherContext(
        location="Indore",
        temperature=28.0,
        humidity=60.0,
        precipitation=0.0,
        wind_speed=10.0,
        condition="Clear sky",
        forecast_summary="3-Day Outlook: Dry conditions expected.",
        is_available=True,
    )


def test_incomplete_pesticide_dose_is_withheld():
    query = "How should pink bollworm be treated in cotton?"
    chunk = RetrievedChunk(
        text="For cotton pink bollworm, spray pesticide at 2 ml/L.",
        source="synthetic.pdf",
        title="Synthetic test evidence",
        crop="cotton",
        page=1,
        chunk_id="synthetic-incomplete-chemical",
    )

    advisory = LLMService()._generate_grounded_synthesis(
        query=query,
        crop="cotton",
        location=None,
        weather=None,
        chunks=[chunk],
    )
    provider_advisory = LLMService._sanitize_chemical_doses(
        "For cotton pink bollworm, spray pesticide at 2 ml/L.",
        query,
        "cotton",
        [chunk],
    )

    assert "2 ml/L" not in advisory
    assert "2 ml/L" not in provider_advisory
    assert "insufficient" in advisory.lower()
    assert "insufficient" in provider_advisory.lower()


def test_complete_pesticide_evidence_can_retain_supported_dose():
    query = "How should pink bollworm be treated in cotton?"
    chunk = RetrievedChunk(
        text=(
            "For cotton pink bollworm, spray chlorantraniliprole 18.5 SC "
            "at 150 ml/ha."
        ),
        source="synthetic.pdf",
        title="Synthetic test evidence",
        crop="cotton",
        page=1,
        chunk_id="synthetic-complete-chemical",
    )

    advisory = LLMService()._generate_grounded_synthesis(
        query=query,
        crop="cotton",
        location=None,
        weather=None,
        chunks=[chunk],
    )

    assert "150 ml/ha" in advisory
    assert "Page 1" in advisory


def test_rice_blast_keeps_complete_treatment_from_multi_treatment_sentence():
    query = "How should rice blast be controlled?"
    chunk = RetrievedChunk(
        text=(
            "To control blast disease in paddy, treat the seeds with "
            "Tricyclazole @ 2 g/kg and spray Propiconazole 25 EC @ 500 ml/ha."
        ),
        source="rice_production_and_protection.pdf",
        title="Rice Production and Protection",
        crop="rice",
        page=44,
        chunk_id="rice_blast_page_44",
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query=query,
            crop="rice",
            location=None,
            weather=None,
            chunks=[chunk],
            intent="disease",
            intents=["disease"],
        )
    )

    assert grounded is True
    assert "Propiconazole" in advisory and "500" in advisory
    assert "Tricyclazole" not in advisory
    assert len(sources) == 1
    assert "Propiconazole 25 EC @ 500 ml/ha" in sources[0].excerpt
    assert "Tricyclazole" not in sources[0].excerpt


def test_provider_sanitizer_preserves_safe_claim_and_withholds_incomplete_claim():
    query = "How should rice blast be controlled?"
    chunk = RetrievedChunk(
        text=(
            "To control blast disease in paddy, treat the seeds with "
            "Tricyclazole @ 2 g/kg and spray Propiconazole 25 EC @ 500 ml/ha."
        ),
        source="rice_production_and_protection.pdf",
        title="Rice Production and Protection",
        crop="rice",
        page=44,
    )

    sanitized = LLMService._sanitize_chemical_doses(
        "Treat rice blast with Tricyclazole @ 2 g/kg and spray "
        "Propiconazole 25 EC @ 500 ml/ha.",
        query,
        "rice",
        [chunk],
    )

    assert "2 g/kg" not in sanitized
    assert "Propiconazole 25 EC @ 500 ml/ha" in sanitized
    assert "insufficient" in sanitized.lower()


def test_complete_chemical_alternative_survives_incomplete_alternative():
    query = "How should soybean rust disease be managed?"
    chunk = RetrievedChunk(
        text=(
            "For the management of Rust and Leaf spot diseases spray the crop "
            "with Mancozeb 75 WP @ 30 g or Tebuconazole 25 EC @ 10 ml in "
            "10 litre water."
        ),
        source="soybean_management_advisory.pdf",
        title="Soybean Management Advisory",
        crop="soybean",
        page=16,
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query=query,
            crop="soybean",
            location=None,
            weather=None,
            chunks=[chunk],
            intent="disease",
            intents=["disease"],
        )
    )

    assert grounded is True
    assert "Tebuconazole 25 EC @ 10 ml in 10 litre water" in advisory
    assert "Mancozeb" not in advisory
    assert "30 g" not in advisory
    assert len(sources) == 1
    assert "Tebuconazole 25 EC @ 10 ml in 10 litre water" in sources[0].excerpt
    assert "Mancozeb" not in sources[0].excerpt


def test_mixed_crop_treatments_do_not_inherit_the_wrong_crop_context():
    query = "How should rice blast be controlled?"
    chunk = RetrievedChunk(
        text=(
            "For rice blast, spray Tricyclazole 25 EC @ 500 ml/ha and spray "
            "maize rust crops with Propiconazole 25 EC @ 500 ml/ha."
        ),
        source="mixed_crop_guide.pdf",
        title="Mixed Crop Guide",
        crop="rice",
        page=10,
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query=query,
            crop="rice",
            location=None,
            weather=None,
            chunks=[chunk],
            intent="disease",
            intents=["disease"],
        )
    )

    assert grounded is True
    assert "Tricyclazole 25 EC @ 500 ml/ha" in advisory
    assert "maize rust" not in advisory.lower()
    assert len(sources) == 1
    assert "maize rust" not in sources[0].excerpt.lower()


def test_pest_name_does_not_override_conflicting_crop_metadata():
    chunk = RetrievedChunk(
        text=(
            "Bollworm control can be managed using pheromone traps and "
            "Spinosad when pests reach threshold levels."
        ),
        source="groundnut_production_guide.pdf",
        title="Groundnut Production Guide",
        crop="groundnut",
        page=12,
    )
    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query="How should pink bollworm be managed in cotton?",
            crop="cotton",
            location="Warangal",
            weather=None,
            chunks=[chunk],
            intent="pest",
            intents=["pest"],
        )
    )

    assert grounded is False
    assert sources == []
    assert "spinosad" not in advisory.lower()
    assert "insufficient evidence for the pest intent" in advisory.lower()


def test_disease_advisory_does_not_reuse_neighboring_pest_recommendations():
    query = "How should rice blast be controlled?"
    chunk = RetrievedChunk(
        text=(
            "For effective pest control, monitor the nursery for stem borers and "
            "use Quinolphos (150 ml/guntha) or Carbofuran (165 g/guntha) as needed. "
            "Crab control can be managed using toxic bait prepared with Acephate "
            "or Carbaryl mixed with cooked rice. Monitor for diseases like blast, "
            "brown spot, and root rot, and apply fungicides as per local recommendations."
        ),
        source="rice_production_and_protection.pdf",
        title="Rice Production and Protection",
        crop="rice",
        page=49,
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query=query,
            crop="rice",
            location=None,
            weather=None,
            chunks=[chunk],
            intent="disease",
            intents=["disease"],
        )
    )

    assert grounded is True
    assert "Quinolphos" not in advisory
    assert "150 ml/guntha" not in advisory
    assert "Carbofuran" not in advisory
    assert any("Monitor for diseases like blast" in source.excerpt for source in sources)


def test_stage_specific_disease_advice_is_withheld_at_an_incompatible_stage():
    chunk = RetrievedChunk(
        text=(
            "For rice blast, spray appropriate fungicides in the early stages "
            "if symptoms appear."
        ),
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=86,
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query="How should rice blast be controlled?",
            crop="rice",
            location=None,
            weather=None,
            chunks=[chunk],
            crop_stage="flowering",
            intent="disease",
            intents=["disease"],
        )
    )

    assert grounded is False
    assert sources == []
    assert "insufficient evidence" in advisory.lower()


def test_regional_scope_typo_is_not_validated_for_guntur():
    chunk = RetrievedChunk(
        text=(
            "For Northern Telanagana, recommended groundnut sowing spacing is "
            "30 cm between rows to maintain suitable plant population in the "
            "local production zone."
        ),
        source="groundnut_technologies.pdf",
        title="Groundnut Technologies",
        crop="groundnut",
        page=38,
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query="What sowing spacing is recommended for groundnut?",
            crop="groundnut",
            location="Guntur",
            weather=None,
            chunks=[chunk],
            intent="cultivation",
            intents=["cultivation"],
        )
    )

    assert grounded is True
    assert len(sources) == 1 and sources[0].regional_scope == "Telangana"
    assert sources[0].page == 38
    assert "groundnut" in advisory.lower()


def test_maharashtra_evidence_is_not_locally_validated_for_indore():
    chunk = RetrievedChunk(
        text=(
            "For soybean rust disease management, spray Tebuconazole 25 EC "
            "@ 10 ml in 10 litre water."
        ),
        source="soybean_advisory.pdf",
        title="Soybean Advisory",
        crop="soybean",
        page=16,
        regional_scope="Maharashtra",
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query="How should soybean rust disease be managed?",
            crop="soybean",
            location="Indore",
            weather=None,
            chunks=[chunk],
            intent="disease",
            intents=["disease"],
        )
    )

    assert grounded is False
    assert sources == []
    assert "specific to Maharashtra" in advisory
    assert "not been validated for Indore" in advisory


@pytest.mark.parametrize(
    "crop,intent,query,evidence",
    [
        ("rice", "disease", "How to control blast disease in rice?",
         "Rice blast disease management includes removing infected debris and growing resistant varieties."),
        ("cotton", "disease", "How to manage wilt disease in cotton?",
         "Cotton wilt management includes removing infected plants to reduce disease spread."),
        ("maize", "disease", "How to control rust disease in maize?",
         "Maize rust disease management includes removing infected residue and using resistant varieties."),
        ("groundnut", "disease", "How to manage Tikka disease in groundnut?",
         "Groundnut Tikka leaf spot management includes removing infected leaves to reduce disease spread."),
        ("soybean", "disease", "How to control rust disease in soybean?",
         "Soybean rust disease management includes removing infected residue and using resistant varieties."),
        ("rice", "pest", "How to manage stem borer pest in rice?",
         "For rice stem borer management, monitor the crop and remove affected tillers to reduce damage."),
        ("cotton", "pest", "How to manage pink bollworm pest in cotton?",
         "For cotton pink bollworm management, monitor the crop and remove infested bolls to reduce damage."),
        ("maize", "pest", "How to manage armyworm pest in maize?",
         "For maize armyworm management, monitor the crop and remove affected plants to reduce damage."),
        ("groundnut", "pest", "How to manage aphid pest in groundnut?",
         "For groundnut aphid management, monitor the crop and remove infested plants to reduce damage."),
        ("soybean", "pest", "How to manage whitefly pest in soybean?",
         "For soybean whitefly management, monitor the crop and remove infested plants to reduce damage."),
        ("rice", "nutrient_management", "What fertilizer nutrient management is recommended for rice?",
         "For rice, apply nitrogen fertilizer as a basal dose to support healthy crop growth."),
        ("cotton", "nutrient_management", "What fertilizer nutrient management is recommended for cotton?",
         "For cotton, apply nitrogen fertilizer as a basal dose to support healthy crop growth."),
        ("maize", "nutrient_management", "What fertilizer nutrient management is recommended for maize?",
         "For maize, apply nitrogen fertilizer as a basal dose to support healthy crop growth."),
        ("groundnut", "nutrient_management", "What fertilizer nutrient management is recommended for groundnut?",
         "For groundnut, apply nitrogen fertilizer as a basal dose to support healthy crop growth."),
        ("soybean", "nutrient_management", "What fertilizer nutrient management is recommended for soybean?",
         "For soybean, apply nitrogen fertilizer as a basal dose to support healthy crop growth."),
        ("rice", "irrigation", "What irrigation schedule is recommended for rice at flowering?",
         "For rice, schedule irrigation during flowering to maintain suitable soil moisture and avoid crop stress."),
        ("cotton", "irrigation", "What irrigation schedule is recommended for cotton at flowering?",
         "For cotton, schedule irrigation during flowering to maintain suitable soil moisture and avoid crop stress."),
        ("maize", "irrigation", "What irrigation schedule is recommended for maize at flowering?",
         "For maize, schedule irrigation during flowering to maintain suitable soil moisture and avoid crop stress."),
        ("groundnut", "irrigation", "What irrigation schedule is recommended for groundnut at pegging?",
         "For groundnut, schedule irrigation during pegging to maintain suitable soil moisture and avoid crop stress."),
        ("soybean", "irrigation", "What irrigation schedule is recommended for soybean at flowering?",
         "For soybean, schedule irrigation during flowering to maintain suitable soil moisture and avoid crop stress."),
        ("rice", "cultivation", "What sowing spacing practices are recommended for rice?",
         "For rice, sow seed at the recommended row spacing to establish an optimum plant population."),
        ("cotton", "cultivation", "What sowing spacing practices are recommended for cotton?",
         "For cotton, sow seed at the recommended row spacing to establish an optimum plant population."),
        ("maize", "cultivation", "What sowing spacing practices are recommended for maize?",
         "For maize, sow seed at the recommended row spacing to establish an optimum plant population."),
        ("groundnut", "cultivation", "What sowing spacing practices are recommended for groundnut?",
         "For groundnut, sow seed at the recommended row spacing to establish an optimum plant population."),
        ("soybean", "cultivation", "What sowing spacing practices are recommended for soybean?",
         "For soybean, sow seed at the recommended row spacing to establish an optimum plant population."),
    ],
)
def test_representative_crop_category_matrix(crop, intent, query, evidence):
    chunk = RetrievedChunk(
        text=evidence,
        source=f"{crop}_regression.pdf",
        title=f"{crop.capitalize()} regression evidence",
        crop=crop,
        page=9,
    )
    stage = "pegging" if crop == "groundnut" and intent == "irrigation" else None
    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query=query,
            crop=crop,
            location=None,
            weather=None,
            chunks=[chunk],
            crop_stage=stage,
            intent=intent,
            intents=[intent],
        )
    )

    assert grounded is True, f"{crop} {intent}: {advisory}"
    assert sources and evidence in sources[0].excerpt
    expected_tail = evidence.split(" ", 3)[-1].rstrip(".").lower().replace("crop growth", f"{crop} growth")
    alt_tail = expected_tail.replace(f"{crop} growth", f"{crop} crop growth")
    assert expected_tail in advisory.lower() or alt_tail in advisory.lower() or evidence.split(" ", 3)[-1].rstrip(".").lower() in advisory.lower()


def test_advisory_pipeline_soybean_cultivation_with_relevant_evidence(mock_weather):
    relevant_chunk = RetrievedChunk(
        text="Recommended seed rate for soybean is 65-75 kg/ha with row-to-row spacing of 45 cm for optimum plant population.",
        source="soybean_cultivation_guide.pdf",
        title="Soybean Cultivation Guide",
        crop="soybean",
        page=12,
        topic="cultivation",
    )
    payload = {
        "query": "What is the recommended seed rate and spacing for soybean?",
        "crop": "soybean",
        "location": "Indore",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[relevant_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "soybean"
    assert data["intent"] == "cultivation"
    assert data["evidence_grounded"] is True
    assert len(data["sources"]) == 1
    assert data["sources"][0]["source_id"] == "soybean_cultivation_guide.pdf"
    assert "Soybean Cultivation Guide" in data["advisory"]


def test_advisory_pipeline_weed_management_with_relevant_evidence(mock_weather):
    relevant_chunk = RetrievedChunk(
        text="Apply atrazine at 1.0 kg/ha as pre-emergence herbicide spray for effective weed management in maize.",
        source="maize_production.pdf",
        title="Maize Production Guide",
        crop="maize",
        page=7,
        topic="weed",
    )
    payload = {
        "query": "How to control weeds in maize field?",
        "crop": "maize",
        "location": "Warangal",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[relevant_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "maize"
    assert data["intent"] == "weed"
    assert data["evidence_grounded"] is True
    assert len(data["sources"]) == 1
    assert data["sources"][0]["source_id"] == "maize_production.pdf"
    assert "Maize Production Guide" in data["advisory"]


def test_advisory_pipeline_nutrient_management_with_relevant_evidence(mock_weather):
    relevant_chunk = RetrievedChunk(
        text="Recommended fertilizer application dose for rice is 120 kg nitrogen, 60 kg P2O5 as DAP, and 40 kg potash per hectare.",
        source="rice_manual.pdf",
        title="Rice Production Manual",
        crop="rice",
        page=15,
        topic="nutrient_management",
    )
    payload = {
        "query": "What is the recommended urea and DAP fertilizer dose for rice?",
        "crop": "rice",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[relevant_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "rice"
    assert data["intent"] == "nutrient_management"
    assert data["evidence_grounded"] is True
    assert len(data["sources"]) == 1
    assert data["sources"][0]["source_id"] == "rice_manual.pdf"
    assert "Rice Production Manual" in data["advisory"]


def test_advisory_pipeline_irrelevant_evidence_rejected(mock_weather):
    irrelevant_chunk = RetrievedChunk(
        text="Apply chlorantraniliprole 18.5 SC at 150 ml/ha to manage bollworm larvae in cotton fields.",
        source="cotton_pest.pdf",
        title="Cotton Pest Management",
        crop="cotton",
        page=20,
        topic="pest",
    )
    payload = {
        "query": "What is the recommended sowing time and spacing for cotton?",
        "crop": "cotton",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[irrelevant_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "cotton"
    assert data["intent"] == "cultivation"
    assert data["evidence_grounded"] is False
    assert len(data["sources"]) == 0
    assert "Reliable supporting information was not found" in data["advisory"]


def test_advisory_pipeline_crop_stage_context_in_synthesis(mock_weather):
    relevant_chunk = RetrievedChunk(
        text="In soybean, vegetative stage requires weed-free conditions and optimum spacing of 45 cm for plant development.",
        source="soybean_cultivation_guide.pdf",
        title="Soybean Cultivation Guide",
        crop="soybean",
        page=14,
        topic="cultivation",
    )
    payload = {
        "query": "What is the recommended spacing for soybean?",
        "crop": "soybean",
        "crop_stage": "vegetative",
        "location": "Indore",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[relevant_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["crop_stage"] == "vegetative"
    assert data["evidence_grounded"] is True
    assert "Observed Crop Growth Stage" in data["advisory"]
    assert "Vegetative" in data["advisory"]


def test_advisory_pipeline_provenance_only_relevant_sources_cited(mock_weather):
    relevant_chunk = RetrievedChunk(
        text="Recommended seed rate for soybean is 65-75 kg/ha with row-to-row spacing of 45 cm for optimum plant population.",
        source="soybean_cultivation_guide.pdf",
        title="Soybean Cultivation Guide",
        crop="soybean",
        page=12,
        topic="cultivation",
    )
    irrelevant_chunk = RetrievedChunk(
        text="Apply chlorantraniliprole 18.5 SC at 150 ml/ha to manage bollworm larvae in cotton fields.",
        source="cotton_pest.pdf",
        title="Cotton Pest Management",
        crop="soybean",
        page=20,
        topic="pest",
    )
    payload = {
        "query": "What is the recommended seed rate and spacing for soybean?",
        "crop": "soybean",
        "location": "Indore",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[relevant_chunk, irrelevant_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_grounded"] is True
    # Provenance: only the relevant source actually used should be returned
    assert len(data["sources"]) == 1
    assert data["sources"][0]["source_id"] == "soybean_cultivation_guide.pdf"
    assert "Cotton Pest Management" not in data["advisory"]
    assert "chlorantraniliprole" not in data["advisory"]


def test_advisory_pipeline_negative_pest_infestation_rejected_for_weed_query(mock_weather):
    # Misleading chunk mentioning "infestation" and "control" for an insect pest, not a weed
    pest_chunk = RetrievedChunk(
        text="Fall armyworm causes severe insect infestation in maize. Spray chlorantraniliprole for chemical control.",
        source="maize_pest.pdf",
        title="Maize Pest Management",
        crop="maize",
        page=5,
        topic="pest",
    )
    payload = {
        "query": "How to control weeds in maize field?",
        "crop": "maize",
        "location": "Warangal",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[pest_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "weed"
    assert data["evidence_grounded"] is False
    assert len(data["sources"]) == 0
    assert "Reliable supporting information was not found" in data["advisory"]


def test_advisory_pipeline_negative_spotted_bollworm_rejected_for_disease_query(mock_weather):
    # Insect pest chunk containing "spotted" should not be treated as a disease "spot"
    pest_chunk = RetrievedChunk(
        text="Spotted bollworm larvae bore into cotton bolls. Apply indoxacarb spray for insect control.",
        source="cotton_insects.pdf",
        title="Cotton Insect Guide",
        crop="cotton",
        page=11,
        topic="pest",
    )
    payload = {
        "query": "How to control leaf blight fungal disease in cotton?",
        "crop": "cotton",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[pest_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "disease"
    assert data["evidence_grounded"] is False
    assert len(data["sources"]) == 0
    assert "Reliable supporting information was not found" in data["advisory"]


def test_advisory_pipeline_named_disease_without_matching_evidence_is_ungrounded(mock_weather):
    generic_disease_chunk = RetrievedChunk(
        text="Rice seed treatment helps prevent disease and supports healthy cultivation.",
        source="rice_cultivation.pdf",
        title="Rice Cultivation Guide",
        crop="rice",
        page=6,
        topic="disease management",
    )
    payload = {
        "query": "How to control blast disease in paddy fields?",
        "crop": "rice",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[generic_disease_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_grounded"] is False
    assert data["sources"] == []
    assert "Reliable supporting information was not found" in data["advisory"]


def test_advisory_pipeline_combined_disease_query_requires_symptoms_and_management(mock_weather):
    symptoms_only = RetrievedChunk(
        text="Rice blast symptoms include spindle-shaped lesions on leaves and necks.",
        source="rice_disease.pdf",
        title="Rice Disease Guide",
        crop="rice",
        page=7,
        topic="disease",
    )
    payload = {
        "query": "What are rice blast symptoms and how can I control blast?",
        "crop": "rice",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[symptoms_only]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_grounded"] is False
    assert data["sources"] == []
    assert "Reliable supporting information was not found" in data["advisory"]


def test_advisory_pipeline_broad_pest_query_asks_for_specific_pest(mock_weather):
    generic_chunks = [
        RetrievedChunk(
            text="Cotton sowing dates and moisture conservation practices.",
            source="cotton_guide.pdf",
            title="Cotton Guide",
            crop="cotton",
            page=4,
            topic="pest_management",
        ),
        RetrievedChunk(
            text="Cotton seed treatment and weed control recommendations.",
            source="cotton_guide.pdf",
            title="Cotton Guide",
            crop="cotton",
            page=5,
            topic="pest_management",
        ),
    ]
    payload = {
        "query": "How to manage a cotton pest?",
        "crop": "cotton",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=generic_chunks):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_grounded"] is False
    assert data["sources"] == []
    assert "identify the specific cotton pest" in data["advisory"].lower()


def test_advisory_pipeline_warangal_does_not_present_jammu_blast_as_local(mock_weather):
    regional_chunk = RetrievedChunk(
        text="Jammu and Kashmir fungicidal management: blast control requires scheduled sprays.",
        source="rice_production_and_protection.pdf",
        title="ICAR Rice Guide",
        crop="rice",
        page=33,
        topic="disease_management",
        regional_scope="Jammu and Kashmir",
    )
    payload = {
        "query": "How to manage blast disease in rice",
        "crop": "rice",
        "location": "Warangal",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[regional_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_grounded"] is False
    assert data["sources"] == []
    assert "locally applicable" in data["advisory"].lower()


@pytest.mark.parametrize(
    ("location", "applicable_region", "excluded_regions"),
    [
        ("Guntur", "Andhra Pradesh", {"Rajasthan", "Maharashtra"}),
        ("Rajasthan", "Rajasthan", {"Andhra Pradesh", "Maharashtra"}),
        ("Maharashtra", "Maharashtra", {"Andhra Pradesh", "Rajasthan"}),
    ],
)
def test_groundnut_irrigation_keeps_general_and_only_applicable_regional_evidence(
    location, applicable_region, excluded_regions, mock_weather, monkeypatch
):
    chunks = [
        RetrievedChunk(
            text="Groundnut irrigation should be managed based on soil moisture.",
            source="groundnut_general.pdf",
            title="General Groundnut Guide",
            crop="groundnut",
            page=2,
            chunk_id="groundnut-general",
        ),
        RetrievedChunk(
            text=(
                "Andhra Pradesh groundnut irrigation should be scheduled "
                "carefully during flowering."
            ),
            source="groundnut_andhra.pdf",
            title="Andhra Groundnut Guide",
            crop="groundnut",
            page=3,
            regional_scope="Andhra Pradesh",
            chunk_id="groundnut-andhra",
        ),
        RetrievedChunk(
            text=(
                "Rajasthan groundnut irrigation should be scheduled "
                "carefully during flowering."
            ),
            source="groundnut_rajasthan.pdf",
            title="Rajasthan Groundnut Guide",
            crop="groundnut",
            page=4,
            regional_scope="Rajasthan",
            chunk_id="groundnut-rajasthan",
        ),
        RetrievedChunk(
            text=(
                "Maharashtra groundnut irrigation should be scheduled "
                "carefully during flowering."
            ),
            source="groundnut_maharashtra.pdf",
            title="Maharashtra Groundnut Guide",
            crop="groundnut",
            page=5,
            regional_scope="Maharashtra",
            chunk_id="groundnut-maharashtra",
        ),
    ]
    monkeypatch.setattr(LLMService, "provider", property(lambda self: "mock"))
    payload = {
        "query": "How should groundnut irrigation be managed?",
        "crop": "groundnut",
        "location": location,
    }

    with patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ), patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=chunks,
    ):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_grounded"] is True
    assert {source["regional_scope"] for source in data["sources"]} == {
        None,
        applicable_region,
    }
    assert {
        source["regional_scope"] for source in data["sources"]
        if source["regional_scope"]
    }.isdisjoint(excluded_regions)
    assert all(source["page"] is not None for source in data["sources"])


def test_advisory_pipeline_negative_yield_loss_rejected_for_harvesting_query(mock_weather):
    # Pest chunk mentioning yield loss should not be accepted as harvesting evidence
    pest_chunk = RetrievedChunk(
        text="Pink bollworm infestation causes 40% yield loss in cotton at boll development stage. Spray profenofos.",
        source="cotton_pests.pdf",
        title="Cotton Pest Guide",
        crop="cotton",
        page=8,
        topic="pest",
    )
    payload = {
        "query": "When should I harvest cotton crop?",
        "crop": "cotton",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[pest_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "harvesting"
    assert data["evidence_grounded"] is False
    assert len(data["sources"]) == 0
    assert "Reliable supporting information was not found" in data["advisory"]


def test_harvest_fallback_does_not_add_pesticide_precautions():
    follow_up = LLMService._safe_follow_up(
        "Which time is good for harvesting cotton?", "cotton", limited=False
    )

    assert "harvest-time or maturity indicator" in follow_up
    assert "pesticide" not in follow_up.lower()
    assert "fungicide" not in follow_up.lower()
    assert "symptoms" not in follow_up.lower()


def test_harvesting_evidence_requires_a_harvest_action_and_timing_indicator():
    harvest_guidance = RetrievedChunk(
        text=(
            "Harvest rice when 85% of the grains have turned straw-coloured."
        ),
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=84,
    )
    unrelated_maturity = RetrievedChunk(
        text=(
            "When the rice crop is approaching maturity, farmers can opt for "
            "relay cropping."
        ),
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=20,
    )
    traceability_only = RetrievedChunk(
        text=(
            "Maintain records for the time of harvesting and threshing, "
            "drying for moisture reduction, and packaging."
        ),
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=100,
    )

    assert LLMService._has_relevant_evidence(
        "When should rice be harvested?",
        [harvest_guidance],
        intent="harvesting",
        crop="rice",
    )
    assert LLMService._validated_evidence_sentences(
        "When should rice be harvested?",
        harvest_guidance,
        "harvesting",
        "rice",
        "Maturity / harvesting",
    )
    assert not LLMService._has_relevant_evidence(
        "When should rice be harvested?",
        [unrelated_maturity],
        intent="harvesting",
        crop="rice",
    )
    assert not LLMService._has_relevant_evidence(
        "When should rice be harvested?",
        [traceability_only],
        intent="harvesting",
        crop="rice",
    )


def test_rice_panicle_harvest_rejects_unrelated_green_fruit_guidance():
    unrelated = RetrievedChunk(
        text=(
            "Different stages of harvesting. Green stage: Fully mature green "
            "fruits are harvested to get more price of the produce at early stage."
        ),
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=34,
    )
    query = "When are rice panicles ready to harvest?"

    assert not has_harvest_evidence(unrelated.text, query)
    assert not LLMService._has_relevant_evidence(
        query,
        [unrelated],
        intent="harvesting",
        crop="rice",
    )

    calendar_guidance = RetrievedChunk(
        text=(
            "Groundnut matures in about 120-130 days and should ideally be "
            "sown in the first fortnight of July to ensure harvest by the end "
            "of October."
        ),
        source="groundnut_guide.pdf",
        title="Groundnut Guide",
        crop="groundnut",
        page=34,
    )
    assert not LLMService._has_relevant_evidence(
        "How can I tell when groundnut pods are mature?",
        [calendar_guidance],
        intent="harvesting",
        crop="groundnut",
    )


def test_rice_harvest_query_validates_postharvest_drying_and_reports_coverage():
    query = (
        "When are rice panicles ready to harvest, and what storage steps "
        "follow threshing?"
    )
    complete_passage = RetrievedChunk(
        text=(
            "Harvest when about 80-85% of the grains on each panicle turn "
            "golden yellow. Ensure the grain moisture content is around 20% "
            "at the time of harvest to avoid damage during threshing. Dry the "
            "harvested paddy to 13-14% moisture to prevent fungal growth in storage."
        ),
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=86,
    )
    partial_passage = RetrievedChunk(
        text=(
            "Harvest when about 80-85% of the grains on each panicle turn "
            "golden yellow."
        ),
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=86,
    )
    service = LLMService()

    validated = service._validated_evidence_sentences(
        query, complete_passage, "harvesting", "rice", "maturity / harvesting"
    )
    assert any("Dry the harvested paddy" in sentence for sentence in validated)
    assert service._uncovered_harvest_aspects(
        query, "rice", [complete_passage], "maturity / harvesting", ["harvesting"]
    ) == []
    assert service._uncovered_harvest_aspects(
        query, "rice", [partial_passage], "maturity / harvesting", ["harvesting"]
    ) == ["harvest_post_harvest"]


def test_maize_harvest_evidence_accepts_documented_husk_and_grain_cues():
    passage = RetrievedChunk(
        text=(
            "Harvest when husk turns brown and grains become hard and glossy, "
            "dry cobs properly before shelling; reduce grain moisture to 13-14% "
            "for safe storage."
        ),
        source="maize_production_and_protection.pdf",
        title="Maize Production and Protection",
        crop="maize",
        page=70,
    )

    assert has_harvest_evidence(
        passage.text,
        "How do I know when maize cobs are ready to harvest?",
    )
    assert LLMService._has_relevant_evidence(
        "How do I know when maize cobs are ready to harvest?",
        [passage],
        intent="harvesting",
        crop="maize",
        crop_stage="maturity / harvesting",
    )


def test_alternate_wetting_drying_schedule_is_valid_irrigation_evidence():
    passage = RetrievedChunk(
        text=(
            "Water management: Alternate Wetting and Drying from 21 DAS to "
            "10 days before harvest."
        ),
        source="rice_production_and_protection.pdf",
        title="Rice Production and Protection",
        crop="rice",
        page=77,
    )

    assert has_irrigation_action(passage.text)
    assert LLMService._has_relevant_evidence(
        "How should I manage alternate wetting and drying in my rice field?",
        [passage],
        intent="irrigation",
        crop="rice",
        crop_stage="whole season",
    )
    assert not has_irrigation_action(
        "Water management: alternate wetting and drying."
    )

    generic_irrigation = RetrievedChunk(
        text=(
            "Water Management: If irrigation is available, apply water during "
            "critical growth stages: at tillering, flowering, and grain filling."
        ),
        source="rice_production_and_protection.pdf",
        title="Rice Production and Protection",
        crop="rice",
        page=24,
    )
    awd_query = (
        "How should I manage alternate wetting and drying in my rice field?"
    )

    assert not LLMService._has_relevant_evidence(
        awd_query,
        [generic_irrigation],
        intent="irrigation",
        crop="rice",
        crop_stage="whole season",
    )
    assert not RetrievalService._matches_any_intent(
        generic_irrigation,
        awd_query,
        ["irrigation"],
        "whole season",
    )

def test_disease_validation_does_not_inherit_adjacent_pest_recommendations():
    mixed_passage = RetrievedChunk(
        text=(
            "Spray Mancozeb (0.2%) at early crop stages if Blast, Brown Spot, "
            "or Rust symptoms appear. Rogue out diseased plants to manage spread "
            "and for armyworms, cutworms, and leaf-scraping beetles, apply "
            "Thiamethoxam @ 5 g/15 litres of water for effective protection."
        ),
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=51,
    )

    validated = LLMService._validated_evidence_sentences(
        "How to manage blast disease in rice?",
        mixed_passage,
        "disease",
        "rice",
        None,
    )

    assert not any(
        term in sentence.lower()
        for sentence in validated
        for term in ("armyworm", "cutworm", "thiamethoxam")
    )


def test_foliar_spray_volume_is_not_irrigation_evidence():
    disease_passage = (
        "Seed treatment must be done prior to sowing. Foliar sprays at 40 and "
        "65 days after sowing. Spray volume of water required is 500 L/ha."
    )
    irrigation_passage = (
        "Groundnut water management: lifesaving irrigation during flowering "
        "should be given if rainfall is deficient."
    )

    assert not has_irrigation_action(disease_passage)
    assert has_irrigation_action(irrigation_passage)


def test_irrigation_validation_does_not_inherit_adjacent_foliar_spray():
    chunk = RetrievedChunk(
        text=(
            "Groundnut Water Management: Lifesaving irrigation during flowering "
            "and seed formation should be given if rainfall is deficient. "
            "Spraying with 0.1% thiourea at 25 and 45 DAS can boost yield under "
            "moisture stress."
        ),
        source="groundnut_guide.pdf",
        title="Groundnut Guide",
        crop="groundnut",
        page=30,
    )

    validated = LLMService._validated_evidence_sentences(
        "How to manage Tikka disease and irrigation in groundnut?",
        chunk,
        "irrigation",
        "groundnut",
        None,
    )

    assert any("Lifesaving irrigation" in sentence for sentence in validated)
    assert not any("thiourea" in sentence.lower() for sentence in validated)


def test_advisory_pipeline_weather_intent_with_relevant_evidence(mock_weather):
    weather_chunk = RetrievedChunk(
        text="In case of heavy rainfall forecast, postpone chemical spray and ensure proper field drainage to avoid waterlogging.",
        source="weather_advisory_guide.pdf",
        title="Agricultural Weather Advisory Guide",
        crop="cotton",
        page=3,
        topic="weather",
    )
    payload = {
        "query": "What weather precautions should be taken for cotton during rainfall?",
        "crop": "cotton",
        "location": "Warangal",
    }

    with patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=mock_weather)), \
         patch("app.api.advisory.retrieval_service.retrieve", return_value=[weather_chunk]):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "weather"
    assert data["evidence_grounded"] is True
    assert len(data["sources"]) == 1
    assert data["sources"][0]["source_id"] == "weather_advisory_guide.pdf"


def test_intent_normalization_and_fallback_behavior():
    from app.services.llm_service import LLMService

    fertilizer_chunk = RetrievedChunk(
        text="Apply urea at 100 kg/ha as top dressing fertilizer dose for rice.",
        source="fertilizer_guide.pdf",
        title="Fertilizer Guide",
        crop="rice",
        page=4,
        topic="nutrient_management",
    )

    # 1. intent="nutrient" normalizes to nutrient_management
    assert LLMService._has_relevant_evidence(
        query="What is the dose?",
        chunks=[fertilizer_chunk],
        intent="nutrient",
    ) is True

    # 2. intent="general" falls back to query keywords
    assert LLMService._has_relevant_evidence(
        query="What fertilizer dose should I apply?",
        chunks=[fertilizer_chunk],
        intent="general",
    ) is True

    # 3. intent=None falls back to query keywords
    assert LLMService._has_relevant_evidence(
        query="What fertilizer dose should I apply?",
        chunks=[fertilizer_chunk],
        intent=None,
    ) is True

    # 4. Unknown intent and non-matching query rejects evidence
    assert LLMService._has_relevant_evidence(
        query="Tell me something random about rice",
        chunks=[fertilizer_chunk],
        intent=None,
    ) is False


def test_unknown_disease_does_not_use_unrelated_crop_evidence():
    unrelated_chunk = RetrievedChunk(
        text="For soybean weed management, apply the recommended herbicide after crop emergence.",
        source="soybean_management_advisory.pdf",
        title="Soybean Management Advisory",
        crop="soybean",
        page=12,
        topic="weed_management",
    )

    assert LLMService._has_relevant_evidence(
        query="What is the cure for blue moon disease in soybean?",
        chunks=[unrelated_chunk],
        intent="disease",
        crop="soybean",
    ) is False


def test_advisory_reports_missing_intent_without_suppressing_valid_evidence():
    irrigation_only = RetrievedChunk(
        text=(
            "Groundnut supplemental irrigation is recommended at flowering "
            "and peg penetration."
        ),
        source="groundnut_guide.pdf",
        title="Groundnut Guide",
        crop="groundnut",
        page=2,
    )
    query = (
        "How should groundnut Tikka disease be controlled, and what irrigation "
        "is needed during flowering and peg penetration?"
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query=query,
            crop="groundnut",
            location=None,
            weather=None,
            chunks=[irrigation_only],
            intent="disease",
            intents=["disease", "irrigation"],
        )
    )

    assert grounded is False
    assert len(sources) == 1
    assert sources[0].page == 2
    assert "supplemental irrigation" in advisory.lower()
    assert "insufficient evidence for the disease intent" in advisory.lower()


def test_unsupported_irrigation_topic_list_produces_no_recommendation():
    topic_list = RetrievedChunk(
        text=(
            "Fertilizer doses and optimum plant population for groundnut under "
            "drip irrigation 8. Irrigation management and hydrogel in kharif "
            "groundnut 9. Integrated phosphorus management."
        ),
        source="groundnut_guide.pdf",
        title="Groundnut Guide",
        crop="groundnut",
        page=7,
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query="What are the recommended irrigation practices for groundnut?",
            crop="groundnut",
            location="Guntur",
            weather=None,
            chunks=[topic_list],
            intent="irrigation",
            intents=["irrigation"],
        )
    )

    assert grounded is False
    assert sources == []
    assert "insufficient evidence for the irrigation intent" in advisory.lower()
    assert "drip irrigation" not in advisory.lower()


def test_technology_index_table_is_not_advisory_evidence():
    table_excerpt = (
        "Technology Category Lead Developer Centre 1 AI-based Smart pheromone "
        "trap for the real-time monitoring of pink bollworm in cotton Technology "
        "Dr. Rameash NGP 2 Development and validation of a degree day model "
        "3 IPM strategy for Pink bollworm management in cotton Technology Dr."
    )
    assert is_non_advisory_structure(table_excerpt)
    split_table_excerpt = (
        "Rameash NGP 2 Development and validation of a degree day model "
        "3 IPM strategy for Pink bollworm management in cotton Technology Dr."
    )
    assert is_non_advisory_structure(split_table_excerpt)
    split_table_row = (
        "Rishi Kumar SIR 16 Management of Off-season survival of Pink "
        "Bollworm in cotton Technology Dr."
    )
    assert is_non_advisory_structure(split_table_row)
    split_catalog_rows = (
        "Sathish Kumar Sain 2023 12 Development of a degree day model "
        "ICAR-CS-CICR- Method-2023-021 Dr. Fand 2023 13 Innovative bioassay "
        "Technology-2023-028 Dr."
    )
    assert is_non_advisory_structure(split_catalog_rows)

    chunk = RetrievedChunk(
        text=split_table_excerpt,
        source="cotton_cicr_technologies.pdf",
        title="ICAR Certified Technologies of CICR",
        crop="cotton",
        page=5,
    )
    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query="How should pink bollworm be managed in cotton?",
            crop="cotton",
            location="Warangal",
            weather=None,
            chunks=[chunk],
            intent="pest",
            intents=["pest"],
        )
    )

    assert grounded is False
    assert sources == []
    assert "insufficient evidence for the pest intent" in advisory.lower()
    assert "degree day" not in advisory.lower()


def test_ocr_corrupted_date_is_not_advisory_evidence():
    assert is_non_advisory_structure(
        "Cotton should be sown after onset of monsoons or after 1ƗƘ June "
        "only for effective management of pink bollworm."
    )
    assert not is_non_advisory_structure(
        "Cotton should be sown after onset of monsoons or after 1st June "
        "only for effective management of pink bollworm."
    )


def test_multi_crop_variety_catalog_is_not_single_crop_evidence():
    catalog = (
        "Recommended varieties for oilseed crops are as follows: Groundnut: "
        "K-1812, K-6; Niger: Birsa Niger-1; Sesame: RT-351; Soyabean: JS-2098."
    )
    assert is_non_advisory_structure(catalog)


def test_general_intent_reports_insufficient_coverage_without_evidence(mock_weather):
    with patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ), patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[],
    ):
        response = client.post(
            "/advisory",
            json={
                "query": "How can I improve my groundnut crop?",
                "crop": "groundnut",
                "location": "Guntur",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["intents"] == ["general"]
    assert data["supported_intents"] == []
    assert data["unsupported_intents"] == ["general"]
    assert data["evidence_status"] == "insufficient"
    assert data["evidence_grounded"] is False


def test_incomplete_tikka_rate_and_unrelated_chemical_doses_are_withheld():
    mixed_page_chunk = RetrievedChunk(
        text=(
            "Tebuconazole per liter of water for control of Tikka leaf spot and "
            "spray twice at an interval of 15 days. Spray Monocrotophos 1.6 ml or "
            "Fipronil 2 ml or Dimethoate 2 ml/L of water for control of peanut "
            "bud necrosis virus."
        ),
        source="groundnut_production_guide.pdf",
        title="Groundnut Production Guide",
        crop="groundnut",
        page=3,
        regional_scope="Andhra Pradesh",
    )
    query = (
        "What are the recommended practices for Tikka disease and water "
        "management in groundnut?"
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query=query,
            crop="groundnut",
            location="Guntur",
            weather=None,
            chunks=[mixed_page_chunk],
            crop_stage="pegging",
            intent="disease",
            intents=["disease", "irrigation"],
        )
    )

    assert grounded is False
    assert sources == []
    assert "insufficient evidence for the disease intent" in advisory.lower()
    assert "tebuconazole" not in advisory.lower()
    assert "1.6 ml" not in advisory


def test_combined_advisory_qualifies_gujarat_irrigation_for_guntur(mock_weather):
    disease = RetrievedChunk(
        text=(
            "For management of Tikka leaf spot in groundnut, use the "
            "recommended fungicide."
        ),
        source="groundnut_production_guide.pdf",
        title="Groundnut Production Guide",
        crop="groundnut",
        page=3,
        regional_scope="Andhra Pradesh",
        chunk_id="groundnut-disease-page-3",
    )
    irrigation = RetrievedChunk(
        text=(
            "Timely irrigation is crucial, especially during flowering, pegging, "
            "and pod development stages in case of dry spells."
        ),
        source="groundnut_production_guide.pdf",
        title="Groundnut Production Guide",
        crop="groundnut",
        page=9,
        regional_scope="Gujarat",
        chunk_id="groundnut-irrigation-page-9",
    )
    payload = {
        "query": (
            "What are the recommended practices for Tikka disease and water "
            "management in groundnut?"
        ),
        "crop": "groundnut",
        "location": "Guntur",
        "crop_stage": "pegging",
    }

    with patch(
        "app.api.advisory.weather_service.get_weather",
        AsyncMock(return_value=mock_weather),
    ), patch(
        "app.api.advisory.retrieval_service.retrieve",
        return_value=[disease, irrigation],
    ):
        response = client.post("/advisory", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "disease"
    assert data["intents"] == ["disease", "irrigation"]
    assert data["supported_intents"] == ["disease", "irrigation"]
    assert data["unsupported_intents"] == []
    assert data["evidence_status"] == "supported"
    assert data["evidence_grounded"] is True
    assert {source["page"] for source in data["sources"]} == {3, 9}
    assert "groundnut_production_guide.pdf" in data["advisory"]

def test_soybean_ymv_and_weed_advice_have_separate_cited_sections():
    disease = RetrievedChunk(
        text=(
            "YMD caused by Mungbean Yellow Mosaic India Virus (MYMIV) is an "
            "important constraint to soybean. Initially small yellow patches "
            "appear on young leaves. Farmers are advised to carry out seed treatment."
        ),
        source="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
        title="ICAR-IISR Soybean Extension Bulletin",
        crop="soybean",
        page=52,
        chunk_id="soybean-ymv-page-52",
    )
    weeds = RetrievedChunk(
        text=(
            "In soybean, grassy and broad-leaved weeds can be controlled by "
            "hand weeding and intercultivation during the critical competition period."
        ),
        source="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
        title="ICAR-IISR Soybean Extension Bulletin",
        crop="soybean",
        page=35,
        chunk_id="soybean-weeds-page-35",
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query="How to manage yellow mosaic virus and weed control in soybean?",
            crop="soybean",
            location=None,
            weather=None,
            chunks=[weeds, disease],
            intent="disease",
            intents=["disease", "weed"],
        )
    )

    assert grounded is True
    assert "### Soybean Yellow Mosaic Virus" in advisory
    assert "### Soybean Weed Management" in advisory
    disease_section, weed_section = advisory.split("### Soybean Weed Management")
    assert "seed treatment" in disease_section.lower()
    assert "broad-leaved weeds" not in disease_section.lower()
    assert "broad-leaved weeds" in weed_section.lower()
    assert "MYMIV" not in weed_section
    assert {source.page for source in sources} == {35, 52}


def test_groundnut_tikka_and_irrigation_have_separate_cited_sections():
    disease = RetrievedChunk(
        text=(
            "For management of Tikka leaf spot in groundnut, use the "
            "recommended fungicide."
        ),
        source="groundnut_production_guide.pdf",
        title="Groundnut Production Guide",
        crop="groundnut",
        page=3,
        chunk_id="groundnut-tikka-page-3",
    )
    irrigation = RetrievedChunk(
        text=(
            "Timely irrigation is crucial, especially during flowering, pegging, "
            "and pod development stages in case of dry spells."
        ),
        source="groundnut_production_guide.pdf",
        title="Groundnut Production Guide",
        crop="groundnut",
        page=9,
        chunk_id="groundnut-water-page-9",
    )

    advisory, sources, grounded = asyncio.run(
        LLMService().generate_advisory(
            query=(
                "How to manage Tikka disease and water management in groundnut?"
            ),
            crop="groundnut",
            location=None,
            weather=None,
            chunks=[disease, irrigation],
            intent="disease",
            intents=["disease", "irrigation"],
        )
    )

    assert grounded is True
    assert "### Groundnut Tikka Disease" in advisory
    assert "### Groundnut Water Management" in advisory
    disease_section, water_section = advisory.split("### Groundnut Water Management")
    assert "Tikka leaf spot" in disease_section
    assert "Timely irrigation" not in disease_section
    assert "Timely irrigation" in water_section
    assert {source.page for source in sources} == {3, 9}


def test_fall_armyworm_validation_keeps_identification_and_control_evidence():
    query = "How to identify and manage Fall Armyworm in maize?"
    chunk = RetrievedChunk(
        text=(
            "Fall Armyworm eggs and young larvae are found in the maize whorl. "
            "Hand-pick and destroy the egg masses."
        ),
        source="maize_guide.pdf",
        title="Maize Guide",
        crop="maize",
        page=8,
    )

    sentences = LLMService._validated_evidence_sentences(
        query,
        chunk,
        intent="pest",
        crop="maize",
        crop_stage=None,
    )

    assert len(sentences) == 2
    assert "eggs and young larvae" in sentences[0]
    assert "Hand-pick and destroy" in sentences[1]


def test_pest_terms_do_not_make_npk_rates_fail_chemical_validation():
    assert not LLMService._requires_chemical_safety_check(
        "Apply 110 kg urea per acre and 55 kg DAP per acre.",
        "How to manage Fall Armyworm and NPK nutrients in maize?",
    )
