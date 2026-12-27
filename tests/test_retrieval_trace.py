"""
Offline tests for Phase 5 Retrieval Trace API (POST /retrieve/trace).

Uses FastAPI TestClient with fake in-memory embedding and vector store doubles
so tests never touch ChromaDB, interactions.db, or external network services.
"""

from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.schemas import RetrievedChunk
from app.main import app
from app.services.retrieval_service import retrieval_service

client = TestClient(app)


def _chunk(chunk_id: str, text: str, crop: str, source: str, page: int, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source=source,
        title="ICAR Kharif Agro-Advisories for Farmers 2025",
        crop=crop,
        page=page,
        year=2025,
        topic="irrigation",
        score=score,
    )


class _FakeEmbedding:
    def embed_query(self, text: str):
        return [0.2, 0.3, 0.4]


class _FakeStore:
    def __init__(self, all_chunks, dense_results):
        self._all_chunks = all_chunks
        self._dense_results = dense_results

    def count(self):
        return len(self._all_chunks)

    def all_chunks(self):
        return list(self._all_chunks)

    def search(self, query_embedding, crop=None, top_k=4):
        items = [c for c in self._dense_results if not crop or c.crop == crop]
        return items[:top_k]


def _patch_retrieval(monkeypatch):
    bad_cotton = _chunk(
        "cotton_p11_bad",
        "Gujarat Stop irrigation 10-12 days before harvesting; harvest when 80-85% grains in the panicle are matured.",
        crop="cotton",
        source="cotton_production_and_protection.pdf",
        page=11,
        score=0.72,
    )
    good_cotton = _chunk(
        "cotton_p6_good",
        "Cotton fields during flowering stage should use drip irrigation to avoid moisture stress and water stagnation.",
        crop="cotton",
        source="cotton_production_and_protection.pdf",
        page=6,
        score=0.68,
    )
    rice_decoy = _chunk(
        "rice_p5_decoy",
        "Rice drip irrigation trial during flowering stage.",
        crop="rice",
        source="rice_production_and_protection.pdf",
        page=5,
        score=0.90,
    )
    store = _FakeStore(
        all_chunks=[bad_cotton, good_cotton, rice_decoy],
        dense_results=[rice_decoy, bad_cotton, good_cotton],
    )
    monkeypatch.setattr(retrieval_service, "embedding", _FakeEmbedding())
    monkeypatch.setattr(retrieval_service, "vector_store", store)
    monkeypatch.setattr(retrieval_service, "_bm25_cache", {})
    monkeypatch.setattr(retrieval_service, "_bm25_cached_count", -1)


def test_retrieve_trace_exposes_real_pipeline_stages_and_validation(monkeypatch):
    _patch_retrieval(monkeypatch)
    monkeypatch.setattr(settings, "debug", True)

    resp = client.post(
        "/retrieve/trace",
        json={
            "query": "What drip irrigation schedule for cotton during flowering stage?",
            "top_k": 5,
            "mode": "hybrid",
            "rrf_k": 60,
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    # Query understanding
    assert data["detected_crop"] == "cotton"
    assert data["intent"] == "irrigation"
    assert data["crop_stage"] == "flowering / reproductive"

    # Filters
    filters = data["filters"]
    assert filters["crop_filter"] == "cotton"
    assert filters["crop_filter_applied"] is True
    assert filters["section_filter"] is None
    assert filters["section_filter_applied"] is False
    assert filters["intent_filter"] == "irrigation"
    assert filters["intent_filter_stage"] == "evidence_validation"
    assert filters["growth_stage"] == "flowering / reproductive"

    # Semantic candidates (rice decoy filtered out by crop filter)
    sem = data["semantic_candidates"]
    assert [c["chunk_id"] for c in sem] == ["cotton_p11_bad", "cotton_p6_good"]
    assert [c["rank"] for c in sem] == [1, 2]
    assert sem[0]["score"] == 0.72
    assert sem[0]["source"] == "cotton_production_and_protection.pdf"
    assert sem[0]["page"] == 11

    # BM25 candidates
    bm25 = data["bm25_candidates"]
    assert len(bm25) == 2
    assert bm25[0]["chunk_id"] == "cotton_p6_good"
    assert bm25[0]["rank"] == 1
    assert bm25[0]["score"] > 0

    # RRF fused results
    rrf = data["rrf_results"]
    assert len(rrf) == 2
    assert [c["rank"] for c in rrf] == [1, 2]
    assert all(c["crop"] == "cotton" for c in rrf)

    # Evidence validation
    ev = data["evidence_validation"]
    assert ev["is_valid"] is True
    assert ev["accepted_count"] == 1
    assert ev["rejected_count"] == 1
    assert ev["accepted_chunks"][0]["chunk_id"] == "cotton_p6_good"
    assert ev["accepted_chunks"][0]["page"] == 6
    assert ev["rejected_chunks"][0]["chunk_id"] == "cotton_p11_bad"
    assert any("unrelated_crop_or_domain_content" in r for r in ev["rejected_chunks"][0]["reasons"])

    # Real timings recorded
    assert "total_ms" in data["timings_ms"]
    assert "validation_ms" in data["timings_ms"]


def test_retrieve_trace_disabled_when_debug_false(monkeypatch):
    _patch_retrieval(monkeypatch)
    monkeypatch.setattr(settings, "debug", False)

    resp = client.post("/retrieve/trace", json={"query": "cotton irrigation"})
    assert resp.status_code == 403
    assert "disabled" in resp.json()["detail"].lower()


def test_normal_retrieve_endpoint_preserved(monkeypatch):
    _patch_retrieval(monkeypatch)
    monkeypatch.setattr(settings, "debug", True)

    resp = client.post("/retrieve", json={"query": "cotton drip irrigation", "crop": "cotton", "top_k": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["crop"] == "cotton"
    # POST /retrieve applies crop-context and irrigation intent filtering, so panicle chunk p11_bad is excluded.
    assert data["total_found"] == 1
    assert [r["chunk_id"] for r in data["results"]] == ["cotton_p6_good"]
    assert all(r["source"] == "cotton_production_and_protection.pdf" for r in data["results"])
    assert all(r["crop"] == "cotton" for r in data["results"])


def test_retrieve_trace_invalid_mode_returns_400(monkeypatch):
    _patch_retrieval(monkeypatch)
    monkeypatch.setattr(settings, "debug", True)

    resp = client.post("/retrieve/trace", json={"query": "cotton irrigation", "mode": "invalid"})
    assert resp.status_code == 400
    assert "Unsupported retrieval mode" in resp.json()["detail"]
