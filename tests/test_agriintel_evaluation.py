from scripts.evaluation.run_agriintel_evaluation import (
    _pool_metrics,
    _query_metrics_row,
    calculate_query_metrics,
)


def test_query_metrics_use_only_final_binary_relevance_and_top_five():
    metrics = calculate_query_metrics(
        ["irrelevant", "partial", "high", "other", "last"],
        {
            "irrelevant": 0,
            "partial": 1,
            "high": 2,
            "other": 0,
            "last": 0,
        },
    )

    assert metrics == {
        "mrr_at_5": 0.5,
        "recall_at_5": 1.0,
        "precision_at_5": 0.4,
    }


def test_query_metrics_are_unavailable_without_final_positive_judgment():
    assert calculate_query_metrics(["candidate"], {}) is None
    assert calculate_query_metrics(["candidate"], {"candidate": 0}) is None


def test_complete_query_pool_metrics_include_judged_negatives_and_positives():
    row = _query_metrics_row(
        query={
            "query_id": "q1",
            "crop": "rice",
            "intent": "disease",
            "query": "How can rice blast be managed?",
        },
        configuration="A_semantic_baseline",
        ranking={
            "retrieved_ids": ["relevant-first", "irrelevant"],
            "latencies_ms": [10.0, 12.0, 11.0],
            "latency_mean_ms": 11.0,
            "latency_sd_ms": 1.0,
            "stable": True,
        },
        pool_status={
            "complete": True,
            "pool_chunk_ids": {"relevant-first", "irrelevant", "relevant-outside-top5"},
            "relevant_ids": {"relevant-first", "relevant-outside-top5"},
        },
        labels={
            "q1": {
                "relevant-first": 2,
                "irrelevant": 0,
                "relevant-outside-top5": 1,
            }
        },
        local_advisory=None,
    )

    assert row["mrr_at_5"] == 1.0
    assert row["recall_at_5"] == 0.5
    assert row["precision_at_5"] == 0.2


def test_crop_metrics_use_only_that_crops_complete_query_pools():
    benchmark = [{"query_id": "q1"}, {"query_id": "q2"}]
    query_status = {
        "q1": {
            "complete": True,
            "relevant_ids": {"relevant"},
        },
        "q2": {
            "complete": True,
            "relevant_ids": {"other-relevant"},
        },
    }
    summary = _pool_metrics(
        benchmark=[benchmark[0]],
        configuration_rows=[
            {
                "query_id": "q1",
                "retrieved_ids": ["relevant"],
                "latencies_ms": [10.0, 12.0],
            }
        ],
        pool={
            ("q1", "relevant"),
            ("q1", "irrelevant"),
            ("q2", "other-relevant"),
            ("q2", "other-irrelevant"),
        },
        query_status=query_status,
        labels={
            "q1": {"relevant": 2, "irrelevant": 0},
            "q2": {"other-relevant": 1, "other-irrelevant": 0},
        },
    )

    assert summary["complete_pooled_judgment_query_count"] == 1
    assert summary["metrics_status"] == "measured_on_complete_pooled_judgments"
    assert summary["metric_query_count"] == 1
    assert summary["final_metrics"] == {
        "mrr_at_5": 1.0,
        "recall_at_5": 1.0,
        "precision_at_5": 0.2,
    }
