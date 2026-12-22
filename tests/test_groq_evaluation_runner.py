import asyncio
import json

import pytest

from evaluation.groq_grounding_review import run_groq_grounding_review as runner
from evaluation.quality_review import run_quality_review as evaluator


def _query(query_id):
    return {
        "query_id": query_id,
        "query": f"Question for {query_id}",
        "crop": "rice",
        "category": "irrigation",
    }


def _result(query, status_code=None):
    failure = (
        {"status_code": status_code, "retry_performed": False}
        if status_code else None
    )
    return {
        **query,
        "execution_error": None,
        "execution_time_ms": 1.0,
        "evidence_validation_status": "supported",
        "evidence_validation": {
            "final_evidence": [{
                "source": "rice_guide.pdf",
                "title": "Rice Guide",
                "crop": "rice",
                "page": 7,
                "text": "Apply water at flowering.",
            }]
        },
        "provider_method": "offline_grounded_synthesis",
        "provider_fallback_reason": "provider failure fallback",
        "provider_http_failure": failure,
        "provider_log_events": [],
        "raw_provider_response_redacted": None,
        "provider_grounding_diagnostics": {
            "accepted": False,
            "claims": [{
                "claim": "Unsupported action",
                "rejection_reasons": [
                    "claim_contains_terms_not_in_a_single_validated_evidence_passage"
                ],
            }],
            "citation_rejections": [],
        },
        "provider_prompt_evidence": [{
            "source": "rice_guide.pdf",
            "title": "Rice Guide",
            "crop": "Rice",
            "page": "7",
            "text": "Apply water at flowering.",
        }],
        "provider_prompt_matches_final_validated_evidence": True,
    }


def test_select_queries_requires_unique_maximum_five_ids():
    rows = [_query(f"RICE-{number}") for number in range(1, 7)]

    with pytest.raises(ValueError, match="At most 5"):
        runner.select_queries(rows, [row["query_id"] for row in rows])
    with pytest.raises(ValueError, match="unique"):
        runner.select_queries(rows, ["RICE-1", "RICE-1"])
    with pytest.raises(ValueError, match="Unknown"):
        runner.select_queries(rows, ["UNKNOWN"])

    selected = runner.select_queries(rows, ["RICE-3", "RICE-1"])
    assert [row["query_id"] for row in selected] == ["RICE-3", "RICE-1"]


def test_live_runner_executes_sequentially_and_stops_after_429(
    tmp_path, monkeypatch
):
    queries = [_query("RICE-01"), _query("COTTON-04"), _query("MAIZE-03")]
    calls = []

    async def fake_run_query(query, execution_mode):
        calls.append(query["query_id"])
        status = 429 if query["query_id"] == "COTTON-04" else None
        return _result(query, status)

    monkeypatch.setattr(evaluator, "run_query", fake_run_query)
    output_dir = tmp_path / "bounded-run"

    summary = asyncio.run(runner.run_selected_queries(queries, output_dir))

    assert calls == ["RICE-01", "COTTON-04"]
    assert summary["executed_query_ids"] == calls
    assert summary["stopped_after_429"] is True
    assert summary["automatic_retries"] == 0
    rows = [
        json.loads(line)
        for line in (output_dir / "results.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert len(rows) == 2
    assert rows[-1]["provider_http_failure"]["status_code"] == 429
    diagnostics = [
        json.loads(line)
        for line in (output_dir / "per_query_diagnostics.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert diagnostics[0]["provider_outcome"] == "provider_not_called"
    assert diagnostics[0]["provider_prompt_matches_final_validated_evidence"] is True
    assert diagnostics[0]["validated_evidence"][0]["crop"] == "rice"
    assert diagnostics[0]["provider_grounding_diagnostics"]["claims"][0][
        "rejection_reasons"
    ]
    assert diagnostics[1]["provider_outcome"] == "rate_limited"


def test_live_runner_refuses_to_overwrite_existing_output(
    tmp_path, monkeypatch
):
    output_dir = tmp_path / "existing-run"
    output_dir.mkdir()
    sentinel = output_dir / "existing.json"
    sentinel.write_text("preserve", encoding="utf-8")

    async def must_not_run(*args):
        raise AssertionError("runner must refuse before calling the evaluator")

    monkeypatch.setattr(evaluator, "run_query", must_not_run)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        asyncio.run(
            runner.run_selected_queries([_query("RICE-01")], output_dir)
        )

    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_evaluation_parser_compares_prompt_to_final_evidence():
    prompt = (
        "RETRIEVED AGRICULTURAL EVIDENCE (CURATED SOURCES):\n"
        "----------------------------------------\n"
        "[Source 1: Rice Guide (rice_guide.pdf), Page 7, Crop: Rice, "
        "Regional scope: general]\n"
        "Apply water at flowering.\n"
        "----------------------------------------\n\n"
        "FARMER QUERY:\n"
    )

    parsed = evaluator._prompt_evidence(prompt)
    final = [{
        "source": "rice_guide.pdf",
        "title": None,
        "page": 7,
        "crop": "rice",
        "text": "Apply water at flowering.",
    }]

    assert len(parsed) == 1
    assert evaluator._evidence_identity(parsed[0]) == (
        evaluator._evidence_identity(final[0])
    )


def test_cli_requires_explicit_live_confirmation():
    with pytest.raises(SystemExit) as error:
        runner.main(["--query-id", "RICE-01"])

    assert error.value.code == 2
