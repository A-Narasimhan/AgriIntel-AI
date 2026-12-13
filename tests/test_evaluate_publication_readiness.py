import math

from scripts import evaluate_publication_readiness as evaluation
from scripts.evaluate_retrieval import calculate_metrics, calculate_ndcg


def test_adjudicated_label_filter_accepts_complete_labels():
    item = {
        "adjudicated": True,
        "human_adjudicated": True,
        "annotation_status": "adjudicated",
        "relevant_chunk_ids": ["a", "b"],
        "relevance_labels": {"a": 2, "b": 1},
    }
    assert evaluation.is_adjudicated_label(item)
    assert evaluation.relevant_ids(item) == {"a", "b"}


def test_adjudicated_label_filter_rejects_blank_heuristic_and_conflict():
    blank = {
        "adjudicated": False,
        "human_adjudicated": False,
        "relevant_chunk_ids": [],
        "relevance_labels": {},
    }
    heuristic = {
        "adjudicated": False,
        "human_adjudicated": False,
        "relevant_chunk_ids": ["a"],
        "relevance_labels": {"a": 2},
    }
    conflict = {
        "adjudicated": True,
        "human_adjudicated": True,
        "label_conflict": True,
        "relevant_chunk_ids": ["a"],
        "relevance_labels": {"a": 2},
    }
    unresolved = {
        "adjudicated": True,
        "human_adjudicated": True,
        "unresolved": True,
        "relevant_chunk_ids": ["a"],
        "relevance_labels": {"a": 1},
    }
    assert not evaluation.is_adjudicated_label(blank)
    assert not evaluation.is_adjudicated_label(heuristic)
    assert not evaluation.is_adjudicated_label(conflict)
    assert not evaluation.is_adjudicated_label(unresolved)


def test_retrieval_metrics_use_top_five_only():
    metrics = calculate_metrics(
        ["a", "b", "c", "d", "e", "f"],
        {"b", "d", "f"},
        top_k=5,
    )
    assert metrics is not None
    assert metrics["precision_at_5"] == 2 / 5
    assert metrics["recall_at_5"] == 2 / 3
    assert metrics["mrr"] == 0.5
    assert metrics["hit_rate_at_5"] == 1.0


def test_ndcg_is_one_for_perfect_graded_ranking():
    ndcg = calculate_ndcg(
        ["a", "b", "c"],
        {"a": 2, "b": 1, "c": 0},
        top_k=5,
    )
    assert ndcg is not None
    assert math.isclose(ndcg, 1.0)


def test_ndcg_rejects_unadjudicated_grade_values():
    assert calculate_ndcg(["a"], {"a": 3}, top_k=5) is None


def test_case_outputs_have_separate_categories():
    result = evaluation.evaluate_cases(None)
    assert set(result) == {
        "crop_mismatch",
        "geographic_mismatch",
        "growth_stage_mismatch",
        "abstention",
    }
    assert all(result[name]["status"] == "not_evaluated" for name in result)


def test_isolated_modes_use_same_query_arguments(monkeypatch):
    calls = []

    class FakeRetrieval:
        def retrieve(self, **kwargs):
            calls.append(("retrieve", kwargs))
            return []

        def _lexical_search(self, **kwargs):
            calls.append(("lexical", kwargs))
            return []

    monkeypatch.setattr(evaluation, "retrieval_service", FakeRetrieval())
    item = {
        "query": "How is rice blast managed?",
        "crop": "rice",
        "intent": "disease",
        "growth_stage": "vegetative",
    }
    for mode in evaluation.VALID_MODES:
        evaluation.retrieve_mode(mode, item)

    modes = [kwargs for _, kwargs in calls]
    assert modes[0]["mode"] == "baseline"
    assert modes[1]["query"] == "How is rice blast managed?"
    assert modes[2]["hybrid"] is True
    assert modes[3]["mode"] == "enhanced"
