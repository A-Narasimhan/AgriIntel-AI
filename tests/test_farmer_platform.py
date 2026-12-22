"""
Tests for Part A (farmer auth & profile) and Part B (dashboard, history, privacy isolation).

Uses isolated temporary SQLite databases and mocks heavy retrieval/weather calls
so tests execute fast with zero external network dependencies.
"""

from datetime import datetime, timedelta, timezone
import sqlite3
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import pytest

from app.core.config import settings
from app.core.schemas import RetrievedChunk, WeatherContext
from app.main import app
from app.services.auth_rate_limiter import auth_rate_limiter
from app.services.auth_service import hash_password, hash_token, verify_password
from app.services.dataset_service import dataset_service

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_db(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_service, "db_path", tmp_path / "test_platform.db")
    dataset_service._init_db()
    auth_rate_limiter.reset()


def _register_farmer(
    email: str = "ramesh@example.com",
    password: str = "Farmer123",
    full_name: str = "Ramesh Reddy",
    location: str = "Warangal",
    preferred_crops=None,
):
    payload = {
        "email": email,
        "password": password,
        "full_name": full_name,
        "location": location,
        "preferred_crops": preferred_crops if preferred_crops is not None else ["cotton", "rice"],
    }
    resp = client.post("/auth/register", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def _auth_header(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# Password & token security tests
# ---------------------------------------------------------------------------

def test_password_hashing_uses_salted_pbkdf2():
    h1 = hash_password("SecretPass1")
    h2 = hash_password("SecretPass1")
    assert h1 != h2
    assert "SecretPass1" not in h1
    assert h1.startswith("pbkdf2_sha256$")
    assert verify_password("SecretPass1", h1) is True
    assert verify_password("WrongPass1", h1) is False


def test_register_stores_hashed_password_and_hashed_token():
    data = _register_farmer(email="secure@example.com", password="StrongPassword9")
    token = data["access_token"]
    farmer = data["farmer"]

    assert "password" not in farmer
    assert "password_hash" not in farmer

    conn = dataset_service._get_connection()
    try:
        user_row = conn.execute(
            "SELECT password_hash FROM farmers WHERE farmer_id = ?",
            (farmer["farmer_id"],),
        ).fetchone()
        assert user_row is not None
        assert user_row["password_hash"] != "StrongPassword9"
        assert verify_password("StrongPassword9", user_row["password_hash"])

        token_row = conn.execute(
            "SELECT token_hash FROM auth_tokens WHERE farmer_id = ?",
            (farmer["farmer_id"],),
        ).fetchone()
        assert token_row is not None
        assert token_row["token_hash"] != token
        assert token_row["token_hash"] == hash_token(token)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Registration, login, logout, expiry tests
# ---------------------------------------------------------------------------

def test_register_duplicate_and_validation_errors():
    _register_farmer(email="dup@example.com")

    dup = client.post("/auth/register", json={
        "email": "DUP@example.com",
        "password": "ValidPassword1",
        "full_name": "Another User",
    })
    assert dup.status_code == 409

    weak = client.post("/auth/register", json={
        "email": "weak@example.com",
        "password": "onlyletters",
        "full_name": "Weak User",
    })
    assert weak.status_code == 400

    bad_crop = client.post("/auth/register", json={
        "email": "crop@example.com",
        "password": "ValidPassword1",
        "full_name": "Crop User",
        "preferred_crops": ["wheat"],
    })
    assert bad_crop.status_code == 400


def test_login_logout_and_protected_endpoints():
    reg = _register_farmer(email="login@example.com", password="LoginPass1")
    assert client.get("/auth/me", headers=_auth_header(reg["access_token"])).status_code == 200

    bad_pw = client.post("/auth/login", json={"email": "login@example.com", "password": "wrong"})
    assert bad_pw.status_code == 401

    login_resp = client.post("/auth/login", json={"email": "LOGIN@example.com", "password": "LoginPass1"})
    assert login_resp.status_code == 200
    token2 = login_resp.json()["access_token"]

    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers=_auth_header("invalid-token")).status_code == 401
    assert client.get("/farmer/dashboard").status_code == 401
    assert client.get("/farmer/interactions").status_code == 401

    logout_resp = client.post("/auth/logout", headers=_auth_header(token2))
    assert logout_resp.status_code == 200
    assert logout_resp.json()["status"] == "logged_out"

    # Revoked token can no longer access protected endpoints
    assert client.get("/auth/me", headers=_auth_header(token2)).status_code == 401


def test_expired_token_is_rejected():
    reg = _register_farmer(email="expire@example.com")
    token = reg["access_token"]
    expired_at = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

    conn = dataset_service._get_connection()
    try:
        with conn:
            conn.execute(
                "UPDATE auth_tokens SET expires_at = ? WHERE token_hash = ?",
                (expired_at, hash_token(token)),
            )
    finally:
        conn.close()

    resp = client.get("/auth/me", headers=_auth_header(token))
    assert resp.status_code == 401
    assert client.get("/farmer/dashboard", headers=_auth_header(token)).status_code == 401
    assert client.get("/farmer/profile", headers=_auth_header(token)).status_code == 401
    assert client.get("/farmer/interactions", headers=_auth_header(token)).status_code == 401
    assert client.post(
        "/advisory",
        headers=_auth_header(token),
        json={"query": "How to identify blast disease in rice?", "crop": "rice"},
    ).status_code == 401


def test_login_and_register_rate_limiting(monkeypatch):
    monkeypatch.setattr(settings, "auth_register_max_attempts", 2)
    monkeypatch.setattr(settings, "auth_register_cooldown_seconds", 60)
    monkeypatch.setattr(settings, "auth_login_max_attempts", 3)
    monkeypatch.setattr(settings, "auth_login_cooldown_seconds", 60)
    monkeypatch.setattr(settings, "auth_rate_limit_window_seconds", 60)

    # First 2 registration attempts allowed; 3rd blocked with 429 + Retry-After
    _register_farmer(email="rl1@example.com")
    _register_farmer(email="rl2@example.com")
    reg_blocked = client.post("/auth/register", json={
        "email": "rl3@example.com",
        "password": "ValidPassword1",
        "full_name": "Blocked Farmer",
    })
    assert reg_blocked.status_code == 429
    assert int(reg_blocked.headers["Retry-After"]) >= 1

    # Repeated failed logins: 3rd failed attempt triggers cooldown (429 + Retry-After)
    assert client.post("/auth/login", json={"email": "rl1@example.com", "password": "wrong"}).status_code == 401
    assert client.post("/auth/login", json={"email": "rl1@example.com", "password": "wrong"}).status_code == 401
    login_blocked = client.post("/auth/login", json={"email": "rl1@example.com", "password": "wrong"})
    assert login_blocked.status_code == 429
    assert int(login_blocked.headers["Retry-After"]) >= 1

    # Subsequent login during cooldown is still blocked even with valid password
    still_blocked = client.post("/auth/login", json={"email": "rl1@example.com", "password": "Farmer123"})
    assert still_blocked.status_code == 429

    # Unaffected normal authentication for a different user
    normal_login = client.post("/auth/login", json={"email": "rl2@example.com", "password": "Farmer123"})
    assert normal_login.status_code == 200
    assert normal_login.json()["farmer"]["email"] == "rl2@example.com"


def test_rate_limit_cooldown_expiry_and_success_resets_failures(monkeypatch):
    import app.services.auth_rate_limiter as rl_module

    fake_now = [1000.0]
    monkeypatch.setattr(rl_module.time, "monotonic", lambda: fake_now[0])
    monkeypatch.setattr(settings, "auth_register_max_attempts", 2)
    monkeypatch.setattr(settings, "auth_register_cooldown_seconds", 30)
    monkeypatch.setattr(settings, "auth_login_max_attempts", 2)
    monkeypatch.setattr(settings, "auth_login_cooldown_seconds", 30)
    monkeypatch.setattr(settings, "auth_rate_limit_window_seconds", 60)

    _register_farmer(email="cool1@example.com", password="CoolPassword1")
    _register_farmer(email="cool2@example.com", password="CoolPassword1")
    assert client.post("/auth/register", json={
        "email": "cool3@example.com",
        "password": "CoolPassword1",
        "full_name": "Cooldown User",
    }).status_code == 429

    # Advance past registration cooldown -> registration succeeds again
    fake_now[0] += 31.0
    reg_after = client.post("/auth/register", json={
        "email": "cool3@example.com",
        "password": "CoolPassword1",
        "full_name": "Cooldown User",
    })
    assert reg_after.status_code == 201

    # Single failed login followed by successful login clears failure counter
    assert client.post("/auth/login", json={"email": "cool1@example.com", "password": "wrong"}).status_code == 401
    assert client.post("/auth/login", json={"email": "cool1@example.com", "password": "CoolPassword1"}).status_code == 200
    # Another single failed login does NOT trigger lockout because success cleared the bucket
    assert client.post("/auth/login", json={"email": "cool1@example.com", "password": "wrong"}).status_code == 401
    # Second consecutive failed login triggers cooldown
    assert client.post("/auth/login", json={"email": "cool1@example.com", "password": "wrong"}).status_code == 429

    # Advance past login cooldown -> legitimate login succeeds again
    fake_now[0] += 31.0
    ok_after = client.post("/auth/login", json={"email": "cool1@example.com", "password": "CoolPassword1"})
    assert ok_after.status_code == 200


def test_rate_limiter_respects_configured_cooldown_and_prunes_stale_entries(monkeypatch):
    import app.services.auth_rate_limiter as rl_module

    fake_now = [2000.0]
    monkeypatch.setattr(rl_module.time, "monotonic", lambda: fake_now[0])
    monkeypatch.setattr(settings, "auth_register_max_attempts", 1)
    monkeypatch.setattr(settings, "auth_register_cooldown_seconds", 45)
    monkeypatch.setattr(settings, "auth_login_max_attempts", 2)
    monkeypatch.setattr(settings, "auth_login_cooldown_seconds", 25)
    monkeypatch.setattr(settings, "auth_rate_limit_window_seconds", 60)

    # Configured registration cooldown duration reflected in Retry-After
    _register_farmer(email="dur@example.com", password="DurPassword1")
    reg_429 = client.post("/auth/register", json={
        "email": "dur2@example.com",
        "password": "DurPassword1",
        "full_name": "Dur User 2",
    })
    assert reg_429.status_code == 429
    assert int(reg_429.headers["Retry-After"]) == 45

    # Configured login cooldown duration reflected in Retry-After
    assert client.post("/auth/login", json={"email": "dur@example.com", "password": "wrong"}).status_code == 401
    login_429 = client.post("/auth/login", json={"email": "dur@example.com", "password": "wrong"})
    assert login_429.status_code == 429
    assert int(login_429.headers["Retry-After"]) == 25

    # Advance past window + cooldown + prune interval and trigger another check -> stale entries evicted
    fake_now[0] += 120.0
    auth_rate_limiter.is_blocked("unrelated-probe-key")
    assert auth_rate_limiter._events == {}
    assert auth_rate_limiter._windows == {}
    assert auth_rate_limiter._cooldowns == {}


def test_logout_revokes_token_across_all_protected_endpoints():
    reg = _register_farmer(email="revoke@example.com", password="RevokePass1")
    tok = reg["access_token"]

    assert client.post("/auth/logout", headers=_auth_header(tok)).status_code == 200
    assert client.post("/auth/logout", headers=_auth_header(tok)).status_code == 401
    assert client.get("/auth/me", headers=_auth_header(tok)).status_code == 401
    assert client.get("/farmer/dashboard", headers=_auth_header(tok)).status_code == 401
    assert client.get("/farmer/profile", headers=_auth_header(tok)).status_code == 401
    assert client.put("/farmer/profile", headers=_auth_header(tok), json={"full_name": "Updated"}).status_code == 401
    assert client.get("/farmer/interactions", headers=_auth_header(tok)).status_code == 401


# ---------------------------------------------------------------------------
# Profile management & password change
# ---------------------------------------------------------------------------

def test_profile_update_and_change_password_revokes_other_sessions():
    reg = _register_farmer(email="prof@example.com", password="OldPassword1")
    token1 = reg["access_token"]
    token2 = client.post(
        "/auth/login",
        json={"email": "prof@example.com", "password": "OldPassword1"},
    ).json()["access_token"]

    upd = client.put(
        "/farmer/profile",
        headers=_auth_header(token1),
        json={
            "full_name": "Ramesh K. Reddy",
            "phone": "+91 9876543210",
            "location": "Guntur",
            "state": "Andhra Pradesh",
            "preferred_crops": ["groundnut", "cotton"],
            "farm_size_acres": 7.5,
        },
    )
    assert upd.status_code == 200
    profile = upd.json()
    assert profile["full_name"] == "Ramesh K. Reddy"
    assert profile["location"] == "Guntur"
    assert profile["preferred_crops"] == ["groundnut", "cotton"]
    assert profile["farm_size_acres"] == 7.5
    assert profile["email"] == "prof@example.com"

    wrong_change = client.post(
        "/farmer/change-password",
        headers=_auth_header(token1),
        json={"current_password": "NopePassword1", "new_password": "NewPassword2"},
    )
    assert wrong_change.status_code == 400

    ok_change = client.post(
        "/farmer/change-password",
        headers=_auth_header(token1),
        json={"current_password": "OldPassword1", "new_password": "NewPassword2"},
    )
    assert ok_change.status_code == 200

    # Current session stays active; other session is revoked
    assert client.get("/auth/me", headers=_auth_header(token1)).status_code == 200
    assert client.get("/auth/me", headers=_auth_header(token2)).status_code == 401

    assert client.post("/auth/login", json={"email": "prof@example.com", "password": "OldPassword1"}).status_code == 401
    assert client.post("/auth/login", json={"email": "prof@example.com", "password": "NewPassword2"}).status_code == 200


# ---------------------------------------------------------------------------
# Farmer dashboard, search/filter history, and strict cross-farmer isolation
# ---------------------------------------------------------------------------

def test_farmer_dashboard_history_filters_and_privacy_isolation():
    farmer_a = _register_farmer(email="farmer.a@example.com", full_name="Farmer A")
    farmer_b = _register_farmer(email="farmer.b@example.com", full_name="Farmer B")
    tok_a, id_a = farmer_a["access_token"], farmer_a["farmer"]["farmer_id"]
    tok_b, id_b = farmer_b["access_token"], farmer_b["farmer"]["farmer_id"]

    # Seed interactions directly for A, B, and one anonymous public row
    dataset_service.log_interaction(
        interaction_id="a-irr-1",
        timestamp="2026-12-10T10:00:00+00:00",
        query="When should I irrigate cotton during flowering?",
        crop="cotton",
        location="Warangal",
        intent="irrigation",
        crop_stage="flowering",
        weather=None,
        advisory="Provide supplemental irrigation during flowering.",
        evidence_grounded=True,
        sources=[],
        farmer_id=id_a,
        weather_policy="included",
        irrigation_decision={"outcome": "irrigation_recommended", "outcome_label": "Irrigation recommended"},
    )
    dataset_service.log_interaction(
        interaction_id="a-dis-2",
        timestamp="2026-12-15T14:30:00+00:00",
        query="How to identify blast disease in rice?",
        crop="rice",
        location="Guntur",
        intent="disease",
        crop_stage="tillering",
        weather=None,
        advisory="Look for spindle-shaped lesions on leaves.",
        evidence_grounded=False,
        sources=[],
        farmer_id=id_a,
        weather_policy="skipped_not_relevant",
    )
    dataset_service.log_interaction(
        interaction_id="b-private-1",
        timestamp="2026-12-16T09:00:00+00:00",
        query="Private soybean query for farmer B",
        crop="soybean",
        location="Indore",
        intent="weed",
        crop_stage="vegetative",
        weather=None,
        advisory="Confidential advisory for B.",
        evidence_grounded=True,
        sources=[],
        farmer_id=id_b,
    )
    dataset_service.log_interaction(
        interaction_id="public-anon-1",
        timestamp="2026-12-12T08:00:00+00:00",
        query="Public anonymous maize query",
        crop="maize",
        location="Hyderabad",
        intent="pest",
        crop_stage="vegetative",
        weather=None,
        advisory="Anonymous public record.",
        evidence_grounded=True,
        sources=[],
        farmer_id=None,
    )

    # Dashboard stats strictly scoped to Farmer A
    dash = client.get("/farmer/dashboard", headers=_auth_header(tok_a))
    assert dash.status_code == 200
    stats = dash.json()["stats"]
    assert stats["total_interactions"] == 2
    assert stats["grounded_interactions"] == 1
    assert stats["irrigation_decisions_count"] == 1
    assert stats["crops_queried"] == {"cotton": 1, "rice": 1}
    assert stats["last_interaction_at"] == "2026-12-15T14:30:00+00:00"

    # Search & filters
    res_search = client.get("/farmer/interactions?search=spindle", headers=_auth_header(tok_a))
    assert res_search.status_code == 200
    assert [r["interaction_id"] for r in res_search.json()["interactions"]] == ["a-dis-2"]

    res_date = client.get(
        "/farmer/interactions?date_from=2026-12-14&date_to=2026-12-15",
        headers=_auth_header(tok_a),
    )
    assert res_date.status_code == 200
    assert [r["interaction_id"] for r in res_date.json()["interactions"]] == ["a-dis-2"]

    res_grounded = client.get(
        "/farmer/interactions?evidence_grounded=true&crop=cotton",
        headers=_auth_header(tok_a),
    )
    assert [r["interaction_id"] for r in res_grounded.json()["interactions"]] == ["a-irr-1"]

    # Farmer A cannot view or delete Farmer B's private history
    assert client.get("/farmer/interactions/b-private-1", headers=_auth_header(tok_a)).status_code == 404
    assert client.delete("/farmer/interactions/b-private-1", headers=_auth_header(tok_a)).status_code == 404

    # Farmer B's record is untouched and accessible to B
    assert client.get("/farmer/interactions/b-private-1", headers=_auth_header(tok_b)).status_code == 200

    # Public /interactions and /interactions/export never expose private farmer records
    pub_list = client.get("/interactions")
    assert pub_list.status_code == 200
    pub_ids = [r["interaction_id"] for r in pub_list.json()["interactions"]]
    assert pub_ids == ["public-anon-1"]

    pub_export = client.get("/interactions/export?format=jsonl")
    assert pub_export.status_code == 200
    assert "b-private-1" not in pub_export.text
    assert "a-irr-1" not in pub_export.text
    assert "public-anon-1" in pub_export.text

    # Farmer A can delete their own record
    del_ok = client.delete("/farmer/interactions/a-dis-2", headers=_auth_header(tok_a))
    assert del_ok.status_code == 200
    assert client.get("/farmer/interactions/a-dis-2", headers=_auth_header(tok_a)).status_code == 404


def test_authenticated_advisory_saves_privately_and_rejects_bad_token():
    reg = _register_farmer(email="adv@example.com")
    tok = reg["access_token"]

    # Invalid token must be rejected, not silently ignored
    bad_resp = client.post(
        "/advisory",
        headers=_auth_header("bad-token-xyz"),
        json={"query": "How to identify blast disease in rice?", "crop": "rice"},
    )
    assert bad_resp.status_code == 401

    mock_chunk = RetrievedChunk(
        text="Blast disease produces spindle-shaped lesions on rice leaves.",
        source="rice_guide.pdf",
        title="Rice Guide",
        crop="rice",
        page=12,
    )
    with patch("app.api.advisory.retrieval_service.retrieve", return_value=[mock_chunk]), \
         patch("app.api.advisory.weather_service.get_weather", AsyncMock()) as mock_weather:
        resp = client.post(
            "/advisory",
            headers=_auth_header(tok),
            json={"query": "How to identify blast disease in rice?", "crop": "rice", "location": "Warangal"},
        )
    assert resp.status_code == 200
    body = resp.json()
    mock_weather.assert_not_awaited()
    assert body["weather_included"] is False
    assert body["weather_policy"] == "skipped_not_relevant"

    # Saved privately to farmer history, excluded from public /interactions
    hist = client.get("/farmer/interactions", headers=_auth_header(tok))
    assert hist.json()["total"] == 1
    assert hist.json()["interactions"][0]["interaction_id"] == body["interaction_id"]
    assert client.get("/interactions").json()["total"] == 0


def test_legacy_sqlite_table_migrates_safely(tmp_path):
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        with conn:
            conn.execute("""
                CREATE TABLE farmer_interactions (
                    interaction_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    query TEXT NOT NULL,
                    crop TEXT NOT NULL,
                    location TEXT,
                    intent TEXT,
                    crop_stage TEXT,
                    weather_summary TEXT,
                    advisory TEXT NOT NULL,
                    evidence_grounded INTEGER NOT NULL,
                    source_count INTEGER NOT NULL,
                    raw_sources_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            conn.execute("""
                INSERT INTO farmer_interactions (
                    interaction_id, timestamp, query, crop, advisory, evidence_grounded, source_count
                ) VALUES ('legacy-1', '2026-09-01T00:00:00Z', 'Legacy query', 'rice', 'Legacy advisory', 1, 0)
            """)
    finally:
        conn.close()

    from app.services.dataset_service import DatasetService
    ds = DatasetService(db_path=legacy_db)
    records = ds.list_interactions(only_public=True)
    assert len(records) == 1
    assert records[0].interaction_id == "legacy-1"
