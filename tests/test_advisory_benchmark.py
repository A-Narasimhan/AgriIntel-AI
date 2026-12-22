import json
from collections import Counter
from pathlib import Path

from scripts.evaluation.run_advisory_benchmark import (
    calculate_reviewed_retrieval_metrics,
    compact_retrieval_runs,
    passages_with_actual_ranks,
    validate_annotations,
    validate_benchmark,
)


ROOT = Path(__file__).resolve().parents[1]


def _read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_benchmark_has_100_balanced_farmer_queries_and_stage_coverage():
    queries = _read_jsonl(ROOT / "evaluation" / "benchmark_queries.jsonl")
    validate_benchmark(queries)

    assert len(queries) == 100
    assert Counter(query["crop"] for query in queries) == {
        "rice": 20,
        "cotton": 20,
        "maize": 20,
        "groundnut": 20,
        "soybean": 20,
    }
    assert all(query["growth_stage"] for query in queries)


def test_unreviewed_annotations_do_not_contribute_to_retrieval_metrics():
    queries = _read_jsonl(ROOT / "evaluation" / "benchmark_queries.jsonl")
    annotations = _read_jsonl(ROOT / "evaluation" / "annotations.jsonl")
    annotation_map = validate_annotations(queries, annotations)

    assert len(annotation_map) == 100
    assert all(
        annotation["relevance_status"] == "needs_review"
        and annotation["expected_evidence_sufficiency"] == "needs_review"
        for annotation in annotations
    )
    assert calculate_reviewed_retrieval_metrics(
        ["candidate"], annotation_map["RICE-001"]
    ) is None


def test_reviewed_retrieval_metrics_require_complete_labels_and_use_top_five():
    annotation = {
        "relevance_status": "reviewed",
        "relevance_complete": True,
        "expected_relevant_passages": [
            {"chunk_id": "relevant-first", "label": 2},
            {"chunk_id": "relevant-later", "label": 1},
        ],
    }

    assert calculate_reviewed_retrieval_metrics(
        ["irrelevant", "relevant-first", "relevant-later", "outside", "last", "sixth"],
        annotation,
    ) == {"recall_at_5": 1.0, "mrr_at_5": 0.5}
    annotation["relevance_complete"] = False
    assert calculate_reviewed_retrieval_metrics(
        ["relevant-first"], annotation
    ) is None


def test_final_passages_keep_actual_retrieval_stage_ranks_and_scores():
    trace = {
        "retrieval_runs": [{
            "intent": "harvesting",
            "semantic_candidates": [{
                "chunk_id": "c1", "rank": 3, "score": 0.72,
                "score_kind": "cosine_similarity",
            }],
            "lexical_candidates": [{
                "chunk_id": "c1", "rank": 1, "score": 8.4,
                "score_kind": "bm25",
            }],
            "fusion_candidates": [{
                "chunk_id": "c1", "rank": 2, "fusion_score": 0.031,
            }],
            "final_candidates": [{
                "chunk_id": "c1", "final_rank": 1, "source": "guide.pdf",
                "page": 7, "text": "Source passage.",
            }],
        }],
    }

    assert passages_with_actual_ranks(trace) == [{
        "intent": "harvesting",
        "chunk_id": "c1",
        "source": "guide.pdf",
        "title": None,
        "page": 7,
        "crop": None,
        "text": "Source passage.",
        "semantic_rank": 3,
        "semantic_score": 0.72,
        "semantic_score_kind": "cosine_similarity",
        "lexical_rank": 1,
        "lexical_score": 8.4,
        "lexical_score_kind": "bm25",
        "rrf_rank": 2,
        "rrf_score": 0.031,
        "final_rank": 1,
    }]


def test_compact_trace_keeps_stage_candidates_without_full_filter_payloads():
    compact = compact_retrieval_runs({
        "retrieval_runs": [{
            "intent": "irrigation",
            "retrieval_mode": "enhanced",
            "semantic_candidates": [
                {"rank": rank, "chunk_id": f"s{rank}", "score": 0.9}
                for rank in range(1, 8)
            ],
            "lexical_candidates": [],
            "fusion_candidates": [],
            "filter_decisions": [
                {"stage": "crop_context", "outcome": "rejected"}
                for _ in range(100)
            ],
        }],
    })[0]

    assert compact["semantic_candidates_count"] == 7
    assert len(compact["semantic_candidates"]) == 5
    assert compact["filter_decision_counts"] == {
        "crop_context": {"rejected": 100}
    }
