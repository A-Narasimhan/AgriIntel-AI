"""
Offline unit tests for Phase 1 KB audit analysis and Phase 2 benchmark metrics.
Does not touch ChromaDB, PDFs, network services, or data/interactions.db.
"""

from types import SimpleNamespace
from data.audit_kb import analyze_chunks
from scripts.test_retrieval import (
    aggregate_metrics,
    compute_percentile,
    is_chunk_relevant,
    score_query_results,
)


def test_analyze_chunks_detects_duplicates_unicode_lengths_and_relevance():
    chunks = [
        {
            "id": "c1",
            "chroma:document": "Rice blast disease management during ϐlowering stage.",
            "crop": "rice",
            "source": "rice.pdf",
            "title": "Rice Guide",
            "institution": "ICAR",
            "year": 2025,
            "topic": "disease",
            "page": 1,
            "chunk_index": 0,
        },
        {
            "id": "c2",
            "chroma:document": "Shared text about fisheries and pond aquaculture management.",
            "crop": "rice",
            "source": "rice.pdf",
            "title": "Rice Guide",
            "institution": "ICAR",
            "year": 2025,
            "topic": "general",
            "page": 2,
            "chunk_index": 1,
        },
        {
            "id": "c3",
            "chroma:document": "Shared text about fisheries and pond aquaculture management.",
            "crop": "cotton",
            "source": "cotton.pdf",
            "title": "Cotton Guide",
            "institution": "ICAR",
            "year": 2025,
            "topic": "general",
            "page": 2,
            "chunk_index": 0,
        },
        {
            "id": "c4",
            "chroma:document": "3.",
            "crop": "groundnut",
            "source": "gn.pdf",
            "title": "GN Guide",
            "institution": "ICAR-DGR",
            "year": 2020,
            "topic": "general",
            "page": 3,
            "chunk_index": 0,
        },
        {
            "id": "c5",
            "chroma:document": "lower start " + ("x" * 1050),
            "crop": "groundnut",
            "source": "gn.pdf",
            "title": "GN Guide",
            "institution": "ICAR-DGR",
            "year": 2020,
            "topic": "general",
            "page": 4,
            "chunk_index": 1,
        },
    ]

    report = analyze_chunks(chunks, registered_filenames=["rice.pdf", "cotton.pdf", "gn.pdf", "empty.pdf"])

    assert report["total_chunks"] == 5
    assert report["registered_sources_with_zero_chunks"] == ["empty.pdf"]
    assert report["metadata_completeness"]["all_required_fields_present"] is True
    assert report["duplicates"]["cross_source_duplicate_groups"] == 1
    assert report["duplicates"]["same_source_duplicate_groups"] == 0
    assert report["duplicates"]["extra_duplicate_chunk_copies"] == 1
    assert report["unicode_corruption"]["affected_chunks"] == 1
    assert "ϐ (U+03D0)" in report["unicode_corruption"]["char_counts"]
    assert report["chunk_lengths"]["below_40_count"] == 1
    assert report["chunk_lengths"]["above_1000_count"] == 1
    assert report["chunk_lengths"]["continuation_lowercase_starts"] == 1
    assert report["heuristic_relevance_by_crop"]["rice"]["non_target_domain_only_count"] == 1


def test_benchmark_metrics_calculation():
    item = {
        "id": "RICE-01",
        "crop": "rice",
        "category": "disease",
        "query": "blast disease control",
        "expected_topics": ["blast", "tricyclazole"],
        "expected_source": "rice_a.pdf",
        "valid_sources": ["rice_a.pdf", "rice_b.pdf"],
    }
    chunks = [
        SimpleNamespace(text="General rice spacing.", crop="rice", source="rice_b.pdf", page=1, score=0.8),
        SimpleNamespace(text="Use tricyclazole for blast.", crop="rice", source="rice_a.pdf", page=2, score=0.75),
        SimpleNamespace(text="Blast symptoms on leaves.", crop="rice", source="rice_a.pdf", page=3, score=0.7),
        SimpleNamespace(text="Unrelated cotton note.", crop="cotton", source="cotton.pdf", page=4, score=0.5),
    ]

    assert is_chunk_relevant(chunks[1].text, chunks[1].crop, "rice", ["blast"]) is True
    assert is_chunk_relevant(chunks[3].text, chunks[3].crop, "rice", ["blast"]) is False

    scored = score_query_results(item=item, chunks=chunks, top_k=4, latency_ms=12.5)
    assert scored["hit_at_k"] is True
    assert scored["topic_recall_at_k"] == 1.0
    assert scored["precision_at_k"] == 0.5
    assert scored["first_relevant_rank"] == 2
    assert scored["reciprocal_rank_at_k"] == 0.5
    assert scored["crop_filter_correct"] is False
    assert scored["primary_source_match_top1"] is False
    assert scored["primary_source_match_topk"] is True
    assert scored["valid_source_match_top1"] is True
    assert scored["valid_source_match_topk"] is True

    agg = aggregate_metrics([scored], top_k=4)
    assert agg["mrr_at_4"] == 0.5
    assert agg["precision_at_4_percent"] == 50.0
    assert agg["latency_ms"]["mean_ms"] == 12.5
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 95) == 38.5
