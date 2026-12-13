import json

from app.core.schemas import RetrievedChunk
from scripts import evaluate_retrieval


class _FakeRetrieval:
    def __init__(self, reranker_status_on_rerank="active"):
        self.calls = []
        self.reranker_status = "disabled"
        self.reranker_status_on_rerank = reranker_status_on_rerank

    def retrieve(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["rerank"]:
            self.reranker_status = self.reranker_status_on_rerank
        return [
            RetrievedChunk(
                text="Rice irrigation evidence during tillering.",
                source="rice.pdf",
                title="Rice",
                crop="rice",
                page=3,
                chunk_id="rice-1",
                score=0.8,
            )
        ]


def _item():
    return {
        "query_id": "RICE-01",
        "query": "How should rice irrigation be managed?",
        "crop": "rice",
        "intent": "irrigation",
        "growth_stage": "tillering",
        "relevant_chunk_ids": ["rice-1"],
        "relevance_labels": {"rice-1": 2},
    }


def test_all_configurations_use_same_top_k_and_distinct_controls(monkeypatch):
    fake = _FakeRetrieval()
    monkeypatch.setattr(evaluate_retrieval, "retrieval_service", fake)

    baseline_names = [
        "A_baseline",
        "B_crop_aware",
        "C_crop_intent_stage",
        "D_full_proposed",
    ]
    for name in baseline_names:
        evaluate_retrieval._query_configuration(_item(), name, rerank_enabled=True)

    assert len(fake.calls) == 4
    assert all(call["top_k"] == 5 for call in fake.calls)
    assert [call["mode"] for call in fake.calls] == [
        "baseline", "enhanced", "enhanced", "enhanced"
    ]
    assert [call["intent"] for call in fake.calls] == [
        None, None, "irrigation", "irrigation"
    ]
    assert [call["growth_stage"] for call in fake.calls] == [
        None, None, "tillering", "tillering"
    ]
    assert [call["crop"] for call in fake.calls] == [
        None, "rice", "rice", "rice"
    ]
    assert [call["hybrid"] for call in fake.calls] == [
        False, False, False, True
    ]
    assert [call["rerank"] for call in fake.calls] == [False, False, False, True]

    results = [
        evaluate_retrieval._query_configuration(
            _item(), name, rerank_enabled=True
        )
        for name in baseline_names
    ]
    assert [result["retrieval_controls"] for result in results] == [
        {
            "crop_filter": False,
            "intent_filter": False,
            "growth_stage_ranking": False,
            "hybrid_rrf": False,
        },
        {
            "crop_filter": True,
            "intent_filter": False,
            "growth_stage_ranking": False,
            "hybrid_rrf": False,
        },
        {
            "crop_filter": True,
            "intent_filter": True,
            "growth_stage_ranking": True,
            "hybrid_rrf": False,
        },
        {
            "crop_filter": True,
            "intent_filter": True,
            "growth_stage_ranking": True,
            "hybrid_rrf": True,
        },
    ]
    assert [result["reranker_status"] for result in results] == [
        "not_requested", "not_requested", "not_requested", "active"
    ]
    assert [result["reranker_fallback"] for result in results] == [
        False, False, False, False
    ]


def test_metrics_treat_labels_one_and_two_as_relevant():
    metrics = evaluate_retrieval.calculate_metrics(
        ["a", "b", "c"], {"b", "c"}, top_k=5
    )

    assert metrics["precision_at_5"] == 2 / 5
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["hit_rate_at_5"] == 1.0


def test_ndcg_treats_adjudicated_graded_labels():
    ndcg = evaluate_retrieval.calculate_ndcg(
        ["a", "b", "c", "d", "e"],
        {"a": 2, "b": 1, "c": 0, "d": 1, "e": 0},
        top_k=5,
    )
    assert ndcg is not None
    assert 0.0 <= ndcg <= 1.0


def test_reranker_fallback_is_explicit(monkeypatch):
    fake = _FakeRetrieval(reranker_status_on_rerank="unavailable")
    monkeypatch.setattr(evaluate_retrieval, "retrieval_service", fake)

    result = evaluate_retrieval._query_configuration(
        _item(), "D_full_proposed", rerank_enabled=True
    )

    assert result["reranker_requested"] is True
    assert result["reranker_status"] == "unavailable"
    assert result["reranker_fallback"] is True


def test_main_reports_and_writes_to_requested_output_directory(
    tmp_path, monkeypatch, capsys
):
    output_dir = tmp_path / "custom-evaluation-output"
    monkeypatch.setattr(
        evaluate_retrieval,
        "evaluate",
        lambda benchmark_path, rerank_enabled: {
            "query_count": 0,
            "metrics_status": "awaiting_human_annotation",
            "details": [],
        },
    )

    evaluate_retrieval.main([
        "--benchmark", str(tmp_path / "benchmark.json"),
        "--output-dir", str(output_dir),
        "--disable-reranker",
    ])

    reported = json.loads(capsys.readouterr().out)
    assert reported["output_dir"] == str(output_dir.resolve())
    assert (output_dir / "retrieval_results.json").is_file()
    assert (output_dir / "retrieval_results.csv").is_file()
