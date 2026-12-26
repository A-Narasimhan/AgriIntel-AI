"""
Tests for Part C (intent-aware weather policy & spraying assessment)
and Part D (evidence-grounded, weather-aware irrigation decision support).
"""

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import pytest

from app.core.schemas import DailyForecast, RetrievedChunk, WeatherContext
from app.main import app
from app.services.dataset_service import dataset_service
from app.services.irrigation_decision_service import (
    SOIL_MOISTURE_NOTICE,
    irrigation_decision_service,
)
from app.services.weather_policy import (
    evaluate_spray_conditions,
    evaluate_weather_policy,
)
from app.services.weather_service import weather_service

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_db(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_service, "db_path", tmp_path / "test_weather_irr.db")
    dataset_service._init_db()


def _dry_weather(location: str = "Warangal") -> WeatherContext:
    return WeatherContext(
        location=location,
        temperature=33.0,
        humidity=42.0,
        precipitation=0.0,
        wind_speed=8.0,
        condition="Clear sky",
        forecast_summary="3-Day Outlook: Dry conditions expected (no significant rain).",
        forecast_days=[
            DailyForecast(date="2026-12-22", temp_max=34.0, temp_min=22.0, precipitation_sum=0.0, precipitation_probability_max=5.0, wind_speed_max=10.0),
            DailyForecast(date="2026-12-23", temp_max=33.5, temp_min=21.5, precipitation_sum=0.5, precipitation_probability_max=10.0, wind_speed_max=9.0),
            DailyForecast(date="2026-12-24", temp_max=34.0, temp_min=22.0, precipitation_sum=0.0, precipitation_probability_max=5.0, wind_speed_max=8.0),
        ],
        total_forecast_rain_mm=0.5,
        max_wind_speed_kmh=10.0,
        is_available=True,
    )


def _rainy_forecast_weather(location: str = "Warangal", total_rain: float = 18.0, current_rain: float = 0.0, prob: float = 80.0) -> WeatherContext:
    return WeatherContext(
        location=location,
        temperature=27.0,
        humidity=82.0,
        precipitation=current_rain,
        wind_speed=12.0,
        condition="Moderate rain" if current_rain > 0 else "Overcast",
        forecast_summary=f"3-Day Outlook: Rain expected ({total_rain} mm over next 3 days).",
        forecast_days=[
            DailyForecast(date="2026-12-22", temp_max=28.0, temp_min=22.0, precipitation_sum=total_rain / 2, precipitation_probability_max=prob, wind_speed_max=14.0),
            DailyForecast(date="2026-12-23", temp_max=27.0, temp_min=21.0, precipitation_sum=total_rain / 2, precipitation_probability_max=prob, wind_speed_max=12.0),
        ],
        total_forecast_rain_mm=total_rain,
        max_wind_speed_kmh=14.0,
        is_available=True,
    )


def _cotton_irrigation_chunk(text: str = "Flowering and boll formation are critical stages in cotton. Provide supplemental irrigation to avoid water stress during flowering.") -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        source="cotton_production_and_protection.pdf",
        title="Cotton Production and Protection",
        crop="cotton",
        page=18,
    )


def _cotton_deferral_chunk(
    text: str = "During flowering in cotton, defer or skip irrigation when rainfall is received or heavy rain is forecast to prevent waterlogging.",
    crop: str = "cotton",
) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        source="cotton_production_and_protection.pdf",
        title="Cotton Production and Protection",
        crop=crop,
        page=19,
    )


# ---------------------------------------------------------------------------
# Part C: Intent-aware weather policy
# ---------------------------------------------------------------------------

def test_disease_identification_skips_weather_by_default():
    decision = evaluate_weather_policy(
        query="How to identify tikka disease spots on groundnut leaves?",
        intents=["disease"],
        location="Guntur",
    )
    assert decision.should_fetch is False
    assert decision.policy == "skipped_not_relevant"
    assert "cannot independently diagnose" in (decision.disease_disclaimer or "").lower()


def test_pesticide_spraying_fetches_weather_even_for_disease_query():
    decision = evaluate_weather_policy(
        query="Should I spray fungicide for rice blast today?",
        intents=["disease"],
        location="Warangal",
    )
    assert decision.should_fetch is True
    assert decision.policy == "included"
    assert decision.mode == "spraying"
    assert decision.disease_disclaimer is not None


def test_irrigation_harvest_and_fertilizer_weather_policies():
    irr = evaluate_weather_policy("When should I irrigate cotton?", ["irrigation"], "Warangal")
    assert irr.should_fetch is True and irr.mode == "irrigation"

    irr_no_loc = evaluate_weather_policy("When should I irrigate cotton?", ["irrigation"], None)
    assert irr_no_loc.should_fetch is False and irr_no_loc.policy == "location_missing"

    harv_plan = evaluate_weather_policy("Can I plan rice harvesting tomorrow?", ["harvesting"], "Warangal")
    assert harv_plan.should_fetch is True and harv_plan.mode == "harvesting"

    harv_static = evaluate_weather_policy("What are maturity signs in groundnut?", ["harvesting"], "Guntur")
    assert harv_static.should_fetch is False and harv_static.policy == "skipped_not_relevant"

    fert_timing = evaluate_weather_policy("When should I apply urea top dressing in maize?", ["nutrient_management"], "Warangal")
    assert fert_timing.should_fetch is True and fert_timing.mode == "fertilizer"

    fert_static = evaluate_weather_policy("What are zinc deficiency symptoms in rice?", ["nutrient_management"], "Warangal")
    assert fert_static.should_fetch is False and fert_static.policy == "skipped_not_relevant"


def test_spray_condition_evaluation():
    suit, note = evaluate_spray_conditions(_rainy_forecast_weather(current_rain=2.5, total_rain=5.0))
    assert suit == "avoid_rain"
    assert "wash-off" in note.lower()

    suit_fcast, _ = evaluate_spray_conditions(_rainy_forecast_weather(current_rain=0.0, total_rain=8.0))
    assert suit_fcast == "avoid_rain"

    high_wind = _dry_weather().model_copy(update={"wind_speed": 20.0})
    suit_wind, note_wind = evaluate_spray_conditions(high_wind)
    assert suit_wind == "caution_wind"
    assert "drift" in note_wind.lower()

    suit_ok, _ = evaluate_spray_conditions(_dry_weather())
    assert suit_ok == "favorable"

    suit_unavail, _ = evaluate_spray_conditions(WeatherContext(location="X", is_available=False))
    assert suit_unavail == "unknown"


def test_weather_service_parses_daily_forecast_safely():
    days, total_rain, max_wind = weather_service._parse_daily_forecast({
        "time": ["2026-12-22", "2026-12-23"],
        "precipitation_sum": [1.5, 3.0],
        "temperature_2m_max": [31.0, 30.0],
        "temperature_2m_min": [21.0, 20.0],
        "precipitation_probability_max": [30, 65],
        "wind_speed_10m_max": [11.0, 16.5],
    })
    assert len(days) == 2
    assert total_rain == 4.5
    assert max_wind == 16.5
    assert days[1].precipitation_probability_max == 65

    # Missing optional arrays do not raise
    days_min, rain_min, wind_min = weather_service._parse_daily_forecast({
        "time": ["2026-12-22"],
        "precipitation_sum": [0.0],
    })
    assert len(days_min) == 1
    assert rain_min == 0.0
    assert wind_min is None


# ---------------------------------------------------------------------------
# Part D: Irrigation decision support engine
# ---------------------------------------------------------------------------

def test_irrigation_decision_missing_inputs_returns_additional_info():
    # Missing stage
    d1 = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage=None,
        location="Warangal",
        weather=_dry_weather(),
        chunks=[_cotton_irrigation_chunk()],
    )
    assert d1.outcome == "additional_information_required"
    assert "crop_stage" in d1.missing_inputs
    assert d1.soil_moisture_notice == SOIL_MOISTURE_NOTICE

    # Missing location & weather
    d2 = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location=None,
        weather=None,
        chunks=[_cotton_irrigation_chunk()],
    )
    assert d2.outcome == "additional_information_required"
    assert "location" in d2.missing_inputs
    assert "weather_data" in d2.missing_inputs

    # Unavailable weather
    d3 = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=WeatherContext(location="Warangal", is_available=False, note="Timeout"),
        chunks=[_cotton_irrigation_chunk()],
    )
    assert d3.outcome == "additional_information_required"
    assert "weather_data" in d3.missing_inputs


def test_irrigation_decision_never_recommends_from_weather_alone():
    d_dry = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_dry_weather(),
        chunks=[],  # No agronomic evidence
    )
    assert d_dry.outcome == "additional_information_required"
    assert "agronomic_evidence" in d_dry.missing_inputs
    assert d_dry.evidence_grounded is False

    d_rain = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_rainy_forecast_weather(total_rain=25.0),
        chunks=[],  # No agronomic evidence
    )
    assert d_rain.outcome == "additional_information_required"
    assert d_rain.evidence_grounded is False


def test_irrigation_decision_recommend_defer_and_ambiguous_outcomes():
    chunk = _cotton_irrigation_chunk()
    deferral_chunk = _cotton_deferral_chunk()

    # Dry outlook + evidence + critical stage -> irrigation_recommended
    rec = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_dry_weather(),
        chunks=[chunk],
    )
    assert rec.outcome == "irrigation_recommended"
    assert rec.outcome_label == "Irrigation recommended"
    assert rec.evidence_grounded is True
    assert len(rec.sources) == 1
    assert "verify root-zone soil moisture" in rec.soil_moisture_notice.lower()

    # Active rain + crop/stage deferral evidence -> irrigation_can_be_deferred
    defer_active = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_rainy_forecast_weather(current_rain=4.0, total_rain=6.0),
        chunks=[deferral_chunk],
    )
    assert defer_active.outcome == "irrigation_can_be_deferred"
    assert defer_active.outcome_label == "Irrigation can potentially be deferred"
    assert len(defer_active.sources) == 1

    # High forecast rain + crop/stage deferral evidence -> irrigation_can_be_deferred
    defer_fcast = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_rainy_forecast_weather(current_rain=0.0, total_rain=16.0, prob=85.0),
        chunks=[deferral_chunk],
    )
    assert defer_fcast.outcome == "irrigation_can_be_deferred"
    assert len(defer_fcast.sources) == 1

    # Moderate/uncertain forecast rain (4 mm, low prob) -> additional_information_required
    ambiguous = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_rainy_forecast_weather(current_rain=0.0, total_rain=4.0, prob=30.0),
        chunks=[chunk],
    )
    assert ambiguous.outcome == "additional_information_required"

    # Maturity stage with withholding evidence -> irrigation_can_be_deferred
    maturity_chunk = _cotton_irrigation_chunk(
        "Withhold irrigation before boll opening and maturity to avoid delayed harvest."
    )
    defer_mat = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="maturity",
        location="Warangal",
        weather=_dry_weather(),
        chunks=[maturity_chunk],
    )
    assert defer_mat.outcome == "irrigation_can_be_deferred"


def test_irrigation_deferral_rejected_without_crop_and_stage_deferral_evidence():
    supplemental_only_chunk = _cotton_irrigation_chunk()

    # Active rain with non-deferral evidence must NOT defer using generic threshold
    active_no_defer_ev = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_rainy_forecast_weather(current_rain=4.0, total_rain=6.0),
        chunks=[supplemental_only_chunk],
    )
    assert active_no_defer_ev.outcome == "additional_information_required"
    assert "deferral_evidence" in active_no_defer_ev.missing_inputs
    assert any(
        r.rule_id == "RULE_DEFERRAL_EVIDENCE" and r.status == "missing"
        for r in active_no_defer_ev.rules_evaluated
    )

    # Heavy forecast rain with non-deferral evidence must NOT defer using generic threshold
    fcast_no_defer_ev = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_rainy_forecast_weather(current_rain=0.0, total_rain=16.0, prob=85.0),
        chunks=[supplemental_only_chunk],
    )
    assert fcast_no_defer_ev.outcome == "additional_information_required"
    assert "deferral_evidence" in fcast_no_defer_ev.missing_inputs

    # Deferral evidence for a different growth stage (vegetative vs flowering) must NOT defer flowering
    wrong_stage_defer = _cotton_deferral_chunk(
        "During vegetative growth in cotton, skip irrigation when heavy rainfall is received."
    )
    res_wrong_stage = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_rainy_forecast_weather(current_rain=4.0, total_rain=16.0, prob=85.0),
        chunks=[supplemental_only_chunk, wrong_stage_defer],
    )
    assert res_wrong_stage.outcome == "additional_information_required"
    assert "deferral_evidence" in res_wrong_stage.missing_inputs

    # Deferral evidence for a different crop (soybean vs cotton) must NOT defer cotton
    wrong_crop_defer = _cotton_deferral_chunk(crop="soybean")
    res_wrong_crop = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_rainy_forecast_weather(current_rain=4.0, total_rain=16.0, prob=85.0),
        chunks=[supplemental_only_chunk, wrong_crop_defer],
    )
    assert res_wrong_crop.outcome == "additional_information_required"
    assert "deferral_evidence" in res_wrong_crop.missing_inputs

    # Generic drainage / "avoid waterlogging" without explicit irrigation-deferral wording must NOT defer
    drainage_only_chunk = _cotton_irrigation_chunk(
        "Flowering is critical in cotton. Provide supplemental irrigation during dry spells. "
        "Avoid waterlogging by draining excess water."
    )
    res_drainage_only = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=_rainy_forecast_weather(current_rain=4.0, total_rain=16.0, prob=85.0),
        chunks=[drainage_only_chunk],
    )
    assert res_drainage_only.outcome == "additional_information_required"
    assert "deferral_evidence" in res_drainage_only.missing_inputs


def test_missing_current_precipitation_not_treated_as_zero():
    dry_unknown_precip = _dry_weather().model_copy(update={"precipitation": None})
    res_dry = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=dry_unknown_precip,
        chunks=[_cotton_irrigation_chunk()],
    )
    assert res_dry.outcome == "additional_information_required"
    assert "current_precipitation" in res_dry.missing_inputs
    assert any(
        r.rule_id == "RULE_ACTIVE_RAIN" and r.status == "missing"
        for r in res_dry.rules_evaluated
    )
    weather_rule = next(r for r in res_dry.rules_evaluated if r.rule_id == "RULE_WEATHER_DATA")
    assert weather_rule.status == "missing"
    assert "unknown" in weather_rule.detail.lower()
    assert "current rain: 0.0 mm" not in weather_rule.detail.lower()

    # Rainy forecast + deferral evidence still requires current precipitation when None
    rainy_unknown_precip = _rainy_forecast_weather(total_rain=18.0, prob=90.0).model_copy(
        update={"precipitation": None}
    )
    res_rainy = irrigation_decision_service.evaluate(
        crop="cotton",
        crop_stage="flowering",
        location="Warangal",
        weather=rainy_unknown_precip,
        chunks=[_cotton_deferral_chunk()],
    )
    assert res_rainy.outcome == "additional_information_required"
    assert "current_precipitation" in res_rainy.missing_inputs
    assert all(
        "observed precipitation is 0.0 mm" not in r.detail.lower()
        for r in res_rainy.rules_evaluated
    )


def test_irrigation_decision_endpoint_and_advisory_integration():
    chunk = _cotton_irrigation_chunk()

    # Unsupported crop rejected
    assert client.post("/decision-support/irrigation", json={"crop": "wheat"}).status_code == 400

    # Authenticated standalone call persists to farmer dashboard
    reg = client.post("/auth/register", json={
        "email": "irr@example.com",
        "password": "IrrPassword1",
        "full_name": "Irr Farmer",
        "location": "Warangal",
    }).json()
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    with patch("app.api.decision_support.retrieval_service.retrieve", return_value=[chunk]), \
         patch("app.api.decision_support.weather_service.get_weather", AsyncMock(return_value=_dry_weather())):
        resp = client.post(
            "/decision-support/irrigation",
            headers=headers,
            json={
                "crop": "cotton",
                "crop_stage": "flowering",
                "location": "Warangal",
                "field_observation": "Topsoil appears dry in afternoon.",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["outcome"] == "irrigation_recommended"
    assert body["field_observation_used"] == "Topsoil appears dry in afternoon."

    dash = client.get("/farmer/dashboard", headers=headers).json()
    assert dash["stats"]["irrigation_decisions_count"] == 1

    # Advisory endpoint also attaches irrigation_decision when intent is irrigation
    with patch("app.api.advisory.retrieval_service.retrieve", return_value=[chunk]), \
         patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=_dry_weather())):
        adv_resp = client.post(
            "/advisory",
            headers=headers,
            json={
                "query": "What is the recommended irrigation schedule during flowering in cotton?",
                "crop": "cotton",
                "crop_stage": "flowering",
                "location": "Warangal",
            },
        )
    assert adv_resp.status_code == 200
    adv_body = adv_resp.json()
    assert adv_body["weather_included"] is True
    assert adv_body["weather_policy"] == "included"
    assert adv_body["irrigation_decision"]["outcome"] == "irrigation_recommended"


@pytest.mark.parametrize(
    "query,crop,stage",
    [
        ("How to identify tikka disease spots on groundnut leaves?", "groundnut", "vegetative"),
        ("What are the symptoms of blast disease in rice?", "rice", "tillering"),
        ("How to recognize yellow mosaic virus in soybean?", "soybean", "vegetative"),
    ],
)
def test_disease_queries_do_not_trigger_weather_requests(query, crop, stage):
    chunk = RetrievedChunk(
        text=f"{crop.capitalize()} disease symptom management guidance passage for testing.",
        source=f"{crop}_guide.pdf",
        title=f"{crop.capitalize()} Guide",
        crop=crop,
        page=4,
    )
    with patch("app.api.advisory.retrieval_service.retrieve", return_value=[chunk]), \
         patch("app.api.advisory.weather_service.get_weather", AsyncMock()) as mock_weather:
        resp = client.post(
            "/advisory",
            json={"query": query, "crop": crop, "crop_stage": stage, "location": "Warangal"},
        )
    assert resp.status_code == 200
    body = resp.json()
    mock_weather.assert_not_awaited()
    assert body["weather_included"] is False
    assert body["weather_policy"] == "skipped_not_relevant"


@pytest.mark.parametrize(
    "query,crop,stage",
    [
        ("What is the recommended irrigation schedule in cotton?", "cotton", "flowering"),
        ("Can I plan rice harvesting tomorrow?", "rice", "maturity"),
        ("Should I spray fungicide for rice blast today?", "rice", "tillering"),
        ("When should I apply urea top dressing in maize?", "maize", "vegetative"),
        ("Should I irrigate or spray pesticide in cotton today?", "cotton", "flowering"),
    ],
)
def test_relevant_intents_trigger_at_most_one_weather_request(query, crop, stage):
    chunk = _cotton_irrigation_chunk() if crop == "cotton" else RetrievedChunk(
        text=f"{crop.capitalize()} agronomic management guidance for testing.",
        source=f"{crop}_guide.pdf",
        title=f"{crop.capitalize()} Guide",
        crop=crop,
        page=6,
    )
    with patch("app.api.advisory.retrieval_service.retrieve", return_value=[chunk]), \
         patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=_dry_weather())) as mock_weather:
        resp = client.post(
            "/advisory",
            json={"query": query, "crop": crop, "crop_stage": stage, "location": "Warangal"},
        )
    assert resp.status_code == 200
    assert mock_weather.await_count == 1
    assert resp.json()["weather_included"] is True


def test_weather_api_failure_does_not_break_advisory_generation():
    chunk = _cotton_irrigation_chunk()
    unavailable_weather = WeatherContext(
        location="Warangal",
        is_available=False,
        weather_policy="unavailable",
        note="Weather API request timed out. Proceeding with static agricultural evidence.",
    )
    with patch("app.api.advisory.retrieval_service.retrieve", return_value=[chunk]), \
         patch("app.api.advisory.weather_service.get_weather", AsyncMock(return_value=unavailable_weather)) as mock_weather:
        resp = client.post(
            "/advisory",
            json={
                "query": "What is the recommended irrigation schedule during flowering in cotton?",
                "crop": "cotton",
                "crop_stage": "flowering",
                "location": "Warangal",
            },
        )
    assert resp.status_code == 200
    mock_weather.assert_awaited_once()
    body = resp.json()
    assert body["weather_included"] is False
    assert body["weather_policy"] == "unavailable"
    assert isinstance(body["advisory"], str) and body["advisory"].strip()
    assert len(body["sources"]) >= 1
    assert body["irrigation_decision"]["outcome"] == "additional_information_required"
    assert "weather_data" in body["irrigation_decision"]["missing_inputs"]
