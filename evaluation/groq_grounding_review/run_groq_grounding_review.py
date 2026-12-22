"""Run at most five explicitly selected live Groq grounding queries."""

import asyncio
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.config import settings
from evaluation.quality_review import run_quality_review as evaluator


OUT_DIR = Path(__file__).resolve().parent
MAX_LIVE_QUERIES = 5
BASELINE_SUMMARY = (
    ROOT_DIR / "evaluation" / "quality_review" / "post_fix_summary.json"
)
BASELINE_RESULTS = (
    ROOT_DIR / "evaluation" / "quality_review" / "post_fix_results.jsonl"
)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _claim_rejection_rows(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    diagnostics = row.get("provider_grounding_diagnostics") or {}
    rejected = []
    for claim in diagnostics.get("claims", []):
        if claim.get("rejection_reasons"):
            rejected.append({
                "claim": claim.get("claim"),
                "reasons": claim["rejection_reasons"],
            })
    for citation in diagnostics.get("citation_rejections", []):
        rejected.append({
            "claim": citation.get("citation"),
            "reasons": [citation.get("reason")],
            "kind": "citation",
        })
    return rejected


def _diagnostic_record(row: Dict[str, Any]) -> Dict[str, Any]:
    failure = row.get("provider_http_failure") or {}
    if failure:
        outcome = (
            "rate_limited"
            if failure.get("status_code") == 429
            else "provider_error_fallback"
        )
    elif row.get("raw_provider_response_redacted") is not None:
        outcome = (
            "grounded_accepted"
            if row.get("provider_method") == "groq"
            else "grounding_rejected_fallback"
        )
    elif row.get("execution_error") is not None:
        outcome = "execution_error"
    else:
        outcome = "provider_not_called"
    return {
        "query_id": row["query_id"],
        "query": row["query"],
        "crop": row["crop"],
        "detected_crop": row.get("detected_crop"),
        "detected_intents": row.get("detected_intents", []),
        "detected_growth_stage": row.get("detected_growth_stage"),
        "evidence_validation_status": row.get("evidence_validation_status"),
        "validated_evidence": [
            {
                "source": item.get("source"),
                "title": item.get("title"),
                "crop": item.get("crop"),
                "page": item.get("page"),
                "text": item.get("text"),
            }
            for item in (row.get("evidence_validation") or {}).get(
                "final_evidence", []
            )
        ],
        "provider_prompt_evidence": row.get("provider_prompt_evidence", []),
        "provider_prompt_matches_final_validated_evidence": row.get(
            "provider_prompt_matches_final_validated_evidence"
        ),
        "raw_provider_response_redacted": row.get(
            "raw_provider_response_redacted"
        ),
        "provider_grounding_diagnostics": row.get(
            "provider_grounding_diagnostics"
        ),
        "rejected_claims": _claim_rejection_rows(row),
        "provider_http_failure": row.get("provider_http_failure"),
        "provider_log_events": row.get("provider_log_events", []),
        "provider_outcome": outcome,
        "provider_method": row.get("provider_method"),
        "provider_fallback_reason": row.get("provider_fallback_reason"),
        "execution_time_ms": row.get("execution_time_ms"),
        "execution_error": row.get("execution_error"),
    }


def _counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    grounding_fallbacks = sum(
        row.get("provider_fallback_reason")
        == "Provider response contained claims outside validated evidence."
        for row in rows
    )
    http_fallbacks = sum(
        row.get("provider_http_failure") is not None
        for row in rows
    )
    multi_intent_bypasses = sum(
        row.get("provider_fallback_reason")
        == "Multiple intents use isolated deterministic synthesis."
        for row in rows
    )
    return {
        "queries": len(rows),
        "completed": sum(row.get("execution_error") is None for row in rows),
        "execution_errors": sum(row.get("execution_error") is not None for row in rows),
        "groq_responses_received": sum(
            row.get("raw_provider_response_redacted") is not None for row in rows
        ),
        "groq_responses_accepted": sum(
            row.get("provider_method") == "groq" for row in rows
        ),
        "groq_grounding_rejections": sum(
            row.get("provider_fallback_reason")
            == "Provider response contained claims outside validated evidence."
            for row in rows
        ),
        "groq_http_failures": sum(
            row.get("provider_http_failure") is not None for row in rows
        ),
        "grounding_fallbacks": grounding_fallbacks,
        "http_failure_fallbacks": http_fallbacks,
        "multi_intent_bypasses": multi_intent_bypasses,
        "all_safe_fallback_or_abstention_responses": sum(
            row.get("provider_method") != "groq"
            for row in rows
            if row.get("execution_error") is None
        ),
        "no_provider_call_or_pre_provider_abstention": sum(
            row.get("raw_provider_response_redacted") is None
            and row.get("provider_http_failure") is None
            and row.get("provider_fallback_reason")
            == "Multiple intents use isolated deterministic synthesis."
            for row in rows
        ),
    }


def _compare_to_baseline(
    rows: List[Dict[str, Any]],
    baseline_summary: Dict[str, Any],
) -> Dict[str, Any]:
    baseline_rows = {
        row["query_id"]: row for row in _read_jsonl(BASELINE_RESULTS)
    }
    comparisons = []
    for row in rows:
        baseline = baseline_rows.get(row["query_id"], {})
        current_diagnostics = row.get("provider_grounding_diagnostics") or {}
        comparisons.append({
            "query_id": row["query_id"],
            "query": row["query"],
            "baseline_evidence_status": baseline.get("evidence_validation_status"),
            "current_evidence_status": row.get("evidence_validation_status"),
            "baseline_provider_method": baseline.get("provider_method"),
            "current_provider_method": row.get("provider_method"),
            "baseline_provider_fallback_reason": baseline.get(
                "provider_fallback_reason"
            ),
            "current_provider_fallback_reason": row.get(
                "provider_fallback_reason"
            ),
            "baseline_raw_response_available": False,
            "current_raw_response_available": (
                row.get("raw_provider_response_redacted") is not None
            ),
            "current_grounding_accepted": current_diagnostics.get("accepted"),
            "current_rejected_claims": _claim_rejection_rows(row),
            "baseline_execution_error": baseline.get("execution_error"),
            "current_execution_error": row.get("execution_error"),
        })
    current_counts = _counts(rows)
    return {
        "baseline_source": str(BASELINE_RESULTS.relative_to(ROOT_DIR)),
        "baseline_summary": baseline_summary,
        "current_full_run_counts": current_counts,
        "baseline_raw_provider_responses_were_not_persisted": True,
        "per_query": comparisons,
    }


def _build_report(
    smoke_rows: List[Dict[str, Any]],
    full_rows: List[Dict[str, Any]],
    baseline_summary: Dict[str, Any],
) -> str:
    smoke_counts = _counts(smoke_rows)
    full_counts = _counts(full_rows)
    lines = [
        "# Groq grounding review",
        "",
        f"- Run timestamp: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Configured provider: `{settings.llm_provider}`",
        f"- Credential configured: `{bool(settings.groq_api_key)}` (value never recorded)",
        f"- Model: `{settings.groq_model}`",
        "- Endpoint: `https://api.groq.com/openai/v1/chat/completions`",
        f"- Timeout: `{settings.groq_timeout_seconds}` seconds",
        "- Request payload: one system and one user message, temperature `0.2`, "
        "max tokens `1000`.",
        "- Response parsing: `choices[0].message.content`; malformed or empty "
        "responses use the safe grounded fallback.",
        "- Retry behavior: **no automatic retries**. Each query makes at most one "
        "Groq HTTP request; 429 and timeout responses fall back immediately.",
        "",
        "## Baseline and current run",
        "",
        f"- Preserved baseline (`post_fix_summary.json`): "
        f"{baseline_summary.get('completed_query_count')}/"
        f"{baseline_summary.get('query_count')} completed; "
        f"{baseline_summary.get('groq_responses_accepted_after_grounding')} accepted, "
        f"{baseline_summary.get('groq_responses_rejected_by_grounder')} grounding "
        f"rejections, {baseline_summary.get('groq_api_transport_failures')} "
        "provider transport failures.",
        f"- Current full run: {full_counts['completed']}/{full_counts['queries']} "
        f"completed; {full_counts['groq_responses_received']} Groq outputs received, "
        f"{full_counts['groq_responses_accepted']} accepted, "
        f"{full_counts['groq_grounding_rejections']} rejected by grounding, "
        f"{full_counts['groq_http_failures']} HTTP/provider failures, and "
        f"{full_counts['execution_errors']} API execution errors.",
        "- The preserved baseline evaluation did not save raw Groq responses. "
        "Those original 14 outputs and claim-level reasons cannot be reconstructed; "
        "raw text and exact claim diagnostics below refer only to this rerun.",
        "",
        "## Five-query real-provider smoke test",
        "",
        f"Executed: {smoke_counts['completed']}/{smoke_counts['queries']}; "
        f"responses received {smoke_counts['groq_responses_received']}; "
        f"grounding accepted {smoke_counts['groq_responses_accepted']}; "
        f"grounding rejected {smoke_counts['groq_grounding_rejections']}; "
        f"provider HTTP failures {smoke_counts['groq_http_failures']}.",
        "",
        "| ID | Category | Evidence status | Groq response | Grounding | HTTP failure |",
        "|---|---|---|---|---|---|",
    ]
    for row in smoke_rows:
        diagnostics = row.get("provider_grounding_diagnostics") or {}
        lines.append(
            f"| {row['query_id']} | {row['category']} | "
            f"{row.get('evidence_validation_status')} | "
            f"{'received' if row.get('raw_provider_response_redacted') is not None else 'none'} | "
            f"{diagnostics.get('accepted', 'not evaluated')} | "
            f"{(row.get('provider_http_failure') or {}).get('status_code', 'none')} |"
        )
    lines.extend([
        "",
        "## Current full-run claim diagnostics",
        "",
    ])
    for row in full_rows:
        raw = row.get("raw_provider_response_redacted")
        diagnostics = row.get("provider_grounding_diagnostics")
        lines.append(
            f"### {row['query_id']} — {row['query']}"
        )
        if raw is None:
            failure = row.get("provider_http_failure")
            if failure:
                lines.append(
                    f"- No response body; request failed: `{failure.get('error')}`, "
                    f"HTTP `{failure.get('status_code')}`, "
                    f"rate headers `{json.dumps(failure.get('rate_limit_headers', {}), sort_keys=True)}`. "
                    "No retry was performed."
                )
            elif row.get("provider_fallback_reason"):
                lines.append(
                    f"- Provider was not called or was bypassed: "
                    f"`{row.get('provider_fallback_reason')}`."
                )
            else:
                lines.append("- No raw response was captured.")
            lines.append("")
            continue
        lines.append(
            f"- Evidence status: `{row.get('evidence_validation_status')}`; "
            f"grounding accepted: `{diagnostics.get('accepted')}`."
        )
        for item in diagnostics.get("claims", []):
            if item.get("rejection_reasons"):
                lines.append(
                    f"- Rejected claim: `{item.get('claim')}`; reasons: "
                    f"`{', '.join(item['rejection_reasons'])}`."
                )
            else:
                lines.append(
                    f"- Accepted claim: `{item.get('claim')}`; matched evidence: "
                    f"`{item.get('matched_evidence')}`."
                )
        for item in diagnostics.get("citation_rejections", []):
            lines.append(
                f"- Rejected citation: `{item.get('citation')}`; "
                f"reason: `{item.get('reason')}`."
            )
        if diagnostics.get("response_rejection_reason"):
            lines.append(
                f"- Response-level reason: "
                f"`{diagnostics['response_rejection_reason']}`."
            )
        lines.append("- Redacted raw response:")
        lines.append("```text")
        lines.append(raw)
        lines.append("```")
        lines.append("")

    rate_limited = [
        row for row in full_rows
        if (row.get("provider_http_failure") or {}).get("status_code") == 429
    ]
    lines.extend([
        "## Rate limits and timeouts",
        "",
        f"- HTTP 429 responses in current full run: {len(rate_limited)}.",
        "- Groq documents `retry-after` and `x-ratelimit-*` response headers. "
        "Available allow-listed headers are persisted per failed query in "
        "`per_query_diagnostics.jsonl`; no account dashboard was accessed.",
        "- The service performs one request per query and does not retry 429 or "
        "timeouts. The configured timeout is recorded above. A timeout does not "
        "prove the server did not process the request, so retrying automatically "
        "could increase quota pressure.",
        "",
        "## Grounding behavior and limitations",
        "",
        "- The original verifier required every provider claim to be an exact "
        "normalized substring of one evidence sentence. That rejected conservative "
        "rewordings and formatting headings as well as genuinely unsupported claims.",
        "- The revised verifier allows only conservative lexical paraphrases whose "
        "substantive terms, numeric values, negation, and listed stage/condition "
        "qualifiers match a single validated evidence passage. It splits independent "
        "action clauses, checks explicit source/page citations against retrieved "
        "validated references, and rejects unsupported terms or mismatched citations.",
        "- This is not a semantic entailment model. Unrecognized synonyms or claim "
        "segmentation ambiguities may still be rejected; that is an intentional "
        "safe fallback rather than a relaxed evidence rule.",
        "- Raw provider content is redacted for configured keys, bearer/API tokens, "
        "emails, phone numbers, and IPv4 addresses before persistence.",
        "",
        "No crop-specific advice is accepted unless grounded against evidence that "
        "already passed the existing evidence and chemical-safety validation.",
        "",
    ])
    return "\n".join(lines)


def select_queries(
    query_rows: List[Dict[str, Any]],
    query_ids: List[str],
) -> List[Dict[str, Any]]:
    if not query_ids:
        raise ValueError("Select between one and five query IDs.")
    if len(query_ids) > MAX_LIVE_QUERIES:
        raise ValueError(f"At most {MAX_LIVE_QUERIES} live queries are allowed.")
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Query IDs must be unique.")
    by_id = {row["query_id"]: row for row in query_rows}
    unknown = [query_id for query_id in query_ids if query_id not in by_id]
    if unknown:
        raise ValueError(f"Unknown query IDs: {', '.join(unknown)}")
    return [by_id[query_id] for query_id in query_ids]


def _bounded_report(
    rows: List[Dict[str, Any]],
    summary: Dict[str, Any],
) -> str:
    lines = [
        "# Bounded Groq grounding run",
        "",
        f"- Started: `{summary['started_at']}`",
        f"- Provider/model: `{summary['configured_provider']}` / "
        f"`{summary['configured_model']}`",
        f"- Executed: {summary['executed_queries']}/"
        f"{summary['requested_queries']}; automatic retries: 0.",
        f"- Responses received: {summary['groq_responses_received']}; "
        f"accepted: {summary['groq_responses_accepted']}; "
        f"grounding rejections: {summary['groq_grounding_rejections']}; "
        f"provider failures: {summary['groq_http_failures']}; "
        f"execution failures: {summary['execution_errors']}.",
        f"- Stopped after HTTP 429: `{summary['stopped_after_429']}`.",
        "",
        "| Query | Provider outcome | Evidence status | Validated source/pages | Fallback |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        details = _diagnostic_record(row)
        evidence_refs = ", ".join(
            f"{item.get('source') or 'unknown'} p.{item.get('page') or 'N/A'}"
            for item in details["validated_evidence"]
        ) or "none"
        lines.append(
            f"| {row['query_id']} | {details['provider_outcome']} | "
            f"{row.get('evidence_validation_status') or 'error'} | "
            f"{evidence_refs} | {row.get('provider_fallback_reason') or 'none'} |"
        )
        diagnostics = row.get("provider_grounding_diagnostics") or {}
        rejected = [
            claim for claim in diagnostics.get("claims", [])
            if claim.get("rejection_reasons")
        ]
        if rejected:
            lines.append("")
            lines.append(f"**{row['query_id']} rejected claims:**")
            lines.extend(
                f"- `{claim.get('claim')}` — "
                f"`{', '.join(claim['rejection_reasons'])}`"
                for claim in rejected
            )
    lines.extend([
        "",
        "Full redacted responses, validated passages, prompt-evidence comparison, "
        "claim diagnostics, fallback reasons, and errors are recorded in "
        "`results.jsonl` and `per_query_diagnostics.jsonl`.",
        "",
    ])
    return "\n".join(lines)


async def run_selected_queries(
    queries: List[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Any]:
    if not queries or len(queries) > MAX_LIVE_QUERIES:
        raise ValueError(f"Select between one and {MAX_LIVE_QUERIES} live queries.")
    ids = [row["query_id"] for row in queries]
    if len(ids) != len(set(ids)):
        raise ValueError("Query IDs must be unique.")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir()

    started_at = datetime.now(timezone.utc).isoformat()
    rows: List[Dict[str, Any]] = []
    stopped_after_429 = False
    with (output_dir / "results.jsonl").open(
        "x", encoding="utf-8", newline="\n"
    ) as results_handle:
        for index, query in enumerate(queries, 1):
            row = await evaluator.run_query(query, "configured_provider")
            rows.append(row)
            results_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            results_handle.flush()
            print(
                f"[{index}/{len(queries)}] {query['query_id']} "
                f"provider={_diagnostic_record(row)['provider_outcome']}"
            )
            if (row.get("provider_http_failure") or {}).get("status_code") == 429:
                stopped_after_429 = True
                break

    summary = {
        **_counts(rows),
        "started_at": started_at,
        "configured_provider": settings.llm_provider,
        "configured_model": settings.groq_model,
        "groq_credential_configured": bool(settings.groq_api_key),
        "requested_queries": len(queries),
        "executed_queries": len(rows),
        "stopped_after_429": stopped_after_429,
        "automatic_retries": 0,
        "executed_query_ids": [row["query_id"] for row in rows],
    }
    (output_dir / "per_query_diagnostics.jsonl").write_text(
        "".join(
            json.dumps(_diagnostic_record(row), ensure_ascii=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    _write_json(output_dir / "summary.json", summary)
    (output_dir / "report.md").write_text(
        _bounded_report(rows, summary),
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run at most five explicitly selected live Groq queries."
    )
    parser.add_argument(
        "--query-id",
        action="append",
        required=True,
        help="Query ID from evaluation/quality_review/queries.jsonl; repeat up to five times.",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Confirm that the selected queries may make real provider requests.",
    )
    args = parser.parse_args(argv)
    if not args.confirm_live:
        parser.error("Pass --confirm-live to enable provider requests.")
    if (settings.llm_provider or "").lower() != "groq":
        parser.error("Configure GROQ as the active provider before a live run.")
    if not settings.groq_api_key:
        parser.error("GROQ_API_KEY is not configured.")
    try:
        selected = select_queries(evaluator.read_queries(), args.query_id)
    except ValueError as exc:
        parser.error(str(exc))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = OUT_DIR / "runs" / run_id
    summary = asyncio.run(run_selected_queries(selected, output_dir))
    print(json.dumps({
        "summary": summary,
        "output_dir": str(output_dir),
        "provider_responses_redacted_before_persistence": True,
    }, indent=2))


if __name__ == "__main__":
    main()
