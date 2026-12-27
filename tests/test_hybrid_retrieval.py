"""
Offline unit tests for Phase 3 hybrid retrieval (BM25 + RRF).

Covers:
- BM25 lexical ranking and exact-term boost
- BM25 crop filtering, empty corpus, and zero-match queries
- RRF score formula accuracy with configurable k
- RRF ranking order and deterministic tie-breaking
- Duplicate handling (same chunk_id fused once; duplicate text suppressed)
- RetrievalService hybrid crop-specific filtering and metadata preservation
"""

import math
import pytest

from app.core.schemas import RetrievedChunk
from app.rag.bm25 import BM25Index, reciprocal_rank_fusion, tokenize
from app.services.retrieval_service import RetrievalService


def _make_chunk(
    chunk_id: str,
    text: str,
    crop: str = "rice",
    source: str = "rice_doc.pdf",
    page: int = 1,
    score: float = 0.5,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source=source,
        title=f"{crop.capitalize()} Advisory",
        crop=crop,
        page=page,
        year=2025,
        topic="management",
        score=score,
    )


class _FakeEmbedding:
    def embed_query(self, text: str):
        return [0.1, 0.2, 0.3]


class _FakeVectorStore:
    def __init__(self, all_chunks, dense_results):
        self._all_chunks = all_chunks
        self._dense_results = dense_results

    def count(self) -> int:
        return len(self._all_chunks)

    def all_chunks(self):
        return list(self._all_chunks)

    def search(self, query_embedding, crop=None, top_k=4):
        items = self._dense_results
        if crop:
            items = [c for c in items if c.crop == crop]
        return items[:top_k]


def test_tokenize_lowercases_and_splits_alphanumeric():
    assert tokenize("Pink Bollworm (ETL) — 5% damage!") == [
        "pink",
        "bollworm",
        "etl",
        "5",
        "damage",
    ]
    assert tokenize("") == []


def test_bm25_ranking_prefers_exact_rare_term_match():
    chunks = [
        _make_chunk("r1", "General rice cultivation and irrigation guidance."),
        _make_chunk("r2", "Apply tricyclazole fungicide to manage rice blast disease."),
        _make_chunk("r3", "Rice blast control: tricyclazole spray at blast onset with tricyclazole."),
    ]
    index = BM25Index(chunks)
    results = index.search("tricyclazole blast", crop="rice", top_k=3)

    assert [c.chunk_id for c in results] == ["r3", "r2"]
    assert results[0].score > results[1].score > 0.0
    assert results[0].source == "rice_doc.pdf"
    assert results[0].page == 1


def test_bm25_crop_filter_and_edge_cases():
    chunks = [
        _make_chunk("r1", "Spray chlorantraniliprole for rice stem borer.", crop="rice", source="rice.pdf"),
        _make_chunk("c1", "Spray chlorantraniliprole for cotton pink bollworm.", crop="cotton", source="cotton.pdf"),
    ]
    index = BM25Index(chunks)

    cotton_only = index.search("chlorantraniliprole", crop="cotton", top_k=5)
    assert len(cotton_only) == 1
    assert cotton_only[0].chunk_id == "c1"
    assert cotton_only[0].crop == "cotton"

    assert index.search("unrelatedtermxyz", crop="cotton", top_k=5) == []
    assert BM25Index([]).search("rice", top_k=5) == []


def test_rrf_score_calculation_and_ranking_order():
    a = _make_chunk("a", "Chunk A text", page=1)
    b = _make_chunk("b", "Chunk B text", page=2)
    c = _make_chunk("c", "Chunk C text", page=3)

    dense_list = [a, b]  # ranks: a=1, b=2
    bm25_list = [c, b]   # ranks: c=1, b=2

    k = 60
    fused = reciprocal_rank_fusion([dense_list, bm25_list], k=k, top_k=3)

    # b appears at rank 2 in both lists -> 2 / 62
    # a and c appear once at rank 1 -> 1 / 61
    assert fused[0].chunk_id == "b"
    assert math.isclose(fused[0].score, (1.0 / (k + 2)) + (1.0 / (k + 2)), abs_tol=1e-6)
    assert math.isclose(fused[1].score, 1.0 / (k + 1), abs_tol=1e-6)
    assert math.isclose(fused[2].score, 1.0 / (k + 1), abs_tol=1e-6)
    # Tie-breaker orders by chunk_id ascending when rrf_score and best_rank tie
    assert [fused[1].chunk_id, fused[2].chunk_id] == ["a", "c"]

    # Configurable k changes score magnitudes
    fused_k10 = reciprocal_rank_fusion([dense_list, bm25_list], k=10, top_k=3)
    assert math.isclose(fused_k10[0].score, 2.0 / 12.0, abs_tol=1e-6)

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([dense_list], k=-1, top_k=2)


def test_rrf_handles_duplicate_chunk_ids_and_duplicate_text():
    c1 = _make_chunk("dup_id", "Identical advisory paragraph.", crop="rice", source="rice.pdf", page=1)
    c1_copy = _make_chunk("dup_id", "Identical advisory paragraph.", crop="rice", source="rice.pdf", page=1)
    c2_same_text = _make_chunk("other_id", "Identical  advisory   paragraph.", crop="cotton", source="cotton.pdf", page=1)
    c3 = _make_chunk("unique_id", "Distinct pink bollworm pheromone trap guidance.", crop="cotton", source="cotton.pdf", page=2)

    fused = reciprocal_rank_fusion([[c1, c1_copy, c2_same_text], [c3]], k=60, top_k=5)

    # dup_id is fused once (duplicate within same list ignored), c2_same_text dropped as duplicate text
    assert [c.chunk_id for c in fused] == ["dup_id", "unique_id"]
    assert math.isclose(fused[0].score, 1.0 / 61, abs_tol=1e-6)
    assert math.isclose(fused[1].score, 1.0 / 61, abs_tol=1e-6)


def test_retrieval_service_hybrid_preserves_crop_filter_and_metadata():
    chunks = [
        _make_chunk(
            "c1",
            "Recommended cotton spacing is 90 cm between rows to maintain an optimal plant population in the field.",
            crop="cotton",
            source="cotton.pdf",
            page=4,
        ),
        _make_chunk(
            "c2",
            "Monitor cotton pink bollworm using pheromone traps and apply recommended management when ETL is exceeded.",
            crop="cotton",
            source="cotton.pdf",
            page=9,
        ),
        _make_chunk(
            "r1",
            "Monitor rice pink bollworm decoy text using pheromone traps in experimental plots.",
            crop="rice",
            source="rice.pdf",
            page=3,
        ),
    ]
    # Dense ranks c1 first, c2 second; BM25 ranks c2 first for "pink bollworm pheromone trap".
    dense = [chunks[0], chunks[1], chunks[2]]
    service = RetrievalService()
    service.embedding = _FakeEmbedding()
    service.vector_store = _FakeVectorStore(all_chunks=chunks, dense_results=dense)

    results = service.retrieve(
        query="pink bollworm pheromone trap",
        crop="cotton",
        top_k=2,
        mode="hybrid",
    )

    assert len(results) == 2
    assert all(r.crop == "cotton" for r in results)
    assert all(r.source == "cotton.pdf" for r in results)
    # c2 appears in both dense (#2) and bm25 (#1), so it must outrank c1 (dense #1 only)
    assert results[0].chunk_id == "c2"
    assert results[0].page == 9
    assert results[1].chunk_id == "c1"
    assert results[1].page == 4


def test_retrieval_service_deduplicates_same_page_and_validates_rrf_k():
    chunks = [
        _make_chunk(
            "s1",
            "Soybean variety RSC 10-46 is resistant to YMV and charcoal rot with black hilum traits.",
            crop="soybean",
            source="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
            page=67,
        ),
        _make_chunk(
            "s2",
            "Soybean variety JS 20-116 shows multiple resistance to YMV, charcoal rot, and leaf spots.",
            crop="soybean",
            source="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
            page=67,
        ),
        _make_chunk(
            "s3",
            "YMD caused by MYMIV in soybean produces small yellow patches on young leaves and mottling.",
            crop="soybean",
            source="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
            page=52,
        ),
    ]
    service = RetrievalService()
    service.embedding = _FakeEmbedding()
    service.vector_store = _FakeVectorStore(all_chunks=chunks, dense_results=chunks)

    trace = {}
    results = service.retrieve(
        query="How to identify yellow mosaic virus symptoms in soybean?",
        crop="soybean",
        top_k=3,
        intent="disease",
        mode="hybrid",
        rrf_k=45,
        trace=trace,
    )

    assert trace["rrf_k"] == 45
    pages = [(c.source, c.page) for c in results]
    assert len(pages) == len(set(pages))
    assert results[0].page == 52

    with pytest.raises(ValueError):
        service.retrieve(query="soybean", crop="soybean", rrf_k=-1)


def test_ymv_select_boost_rejects_mixed_rajmash_and_keeps_soybean_p52():
    query = "How to identify yellow mosaic virus symptoms in soybean?"
    mixed_p6 = _make_chunk(
        "soybean_management_advisory_p6_c0_a571c4e0",
        "Jammu & Kashmir\nSoybean\n"
        "Apply basal dose during the final ploughing: Urea: 15 kg/ha. "
        "Recommended Varieties: Shalimar Moong-1 & Shalimar Moong-2\n"
        "Rajmash (Kidney Bean)\n"
        "Bean Common mosaic virus: Downward curling of foliage is diagnostic character. "
        "The leaves of infected plants become mottled, chlorotic, puckered and tend to droop. "
        "Recommended Varieties: Shalimar Soybean-1 & Shalimar Soybean-2.",
        crop="soybean",
        source="soybean_management_advisory.pdf",
        page=6,
    )
    valid_p52 = _make_chunk(
        "soybean_icar_iisr_extension_bulletin_18_2023_p52_c2_027e5834",
        "YMD caused by Mungbean Yellow Mosaic India Virus (MYMIV) is one of the important "
        "constraints to soybean in Central India, while Mungbean Yellow Mosaic Virus (MYMV) "
        "in South India. Initially small yellow patches or spots appear on young leaves.",
        crop="soybean",
        source="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
        page=52,
    )
    valid_p68 = _make_chunk(
        "soybean_icar_iisr_extension_bulletin_18_2023_p68_c9_7f8802ba",
        "Soybean variety is highly resistant to YMV disease and pod blight, resistant to "
        "charcoal rot, brown spots, purple seed spot, and Soybean mosaic virus.",
        crop="soybean",
        source="soybean_icar_iisr_extension_bulletin_18_2023.pdf",
        page=68,
    )

    assert RetrievalService._ymv_select_boost(mixed_p6, query) == 0
    assert RetrievalService._ymv_select_boost(valid_p52, query) == 150

    service = RetrievalService()
    service.embedding = _FakeEmbedding()
    service.vector_store = _FakeVectorStore(
        all_chunks=[mixed_p6, valid_p52, valid_p68],
        dense_results=[mixed_p6, valid_p68, valid_p52],
    )
    results = service.retrieve(
        query=query,
        crop="soybean",
        top_k=5,
        intent="disease",
        growth_stage="vegetative",
        mode="hybrid",
    )

    ids = [c.chunk_id for c in results]
    assert ids[0] == valid_p52.chunk_id
    assert mixed_p6.chunk_id not in ids
    assert valid_p68.chunk_id in ids
