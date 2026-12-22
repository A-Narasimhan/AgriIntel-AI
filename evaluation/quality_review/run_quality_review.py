"""Run the 35-query advisory quality review through the real API pipeline."""

import argparse
import asyncio
import csv
import json
import logging
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.api.advisory import _weather_is_relevant, generate_advisory
from app.core.config import settings
from app.core.schemas import AdvisoryRequest
from app.rag.vector_store import vector_store
from app.services.dataset_service import dataset_service
from app.services.llm_service import (
    GroqUnavailableError,
    LLMService,
    llm_service,
)
from scripts.evaluation.run_advisory_benchmark import (
    _safe_error,
    passages_with_actual_ranks,
)


QUERY_PATH = Path(__file__).with_name("queries.jsonl")
OUT_DIR = Path(__file__).resolve().parent


def read_queries() -> List[Dict[str, Any]]:
    with QUERY_PATH.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    ids = [row["query_id"] for row in rows]
    crops = Counter(row["crop"] for row in rows)
    if len(ids) != len(set(ids)) or len(rows) < 30:
        raise ValueError("Query IDs must be unique and the review must include 30+ queries.")
    if crops != Counter({
        "rice": 7, "cotton": 7, "maize": 7, "groundnut": 7, "soybean": 7,
    }):
        raise ValueError("Expected seven independently written queries per crop.")
    return rows


class ProviderLogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(
            _safe_error(RuntimeError(record.getMessage()))["message"]
        )


def _normalized(text: str) -> str:
    return " ".join((text or "").split()).casefold()


def _redact_sensitive_text(text: str) -> str:
    redacted = text or ""
    for secret in (
        settings.groq_api_key,
        settings.gemini_api_key,
        settings.openai_api_key,
    ):
        if secret:
            redacted = redacted.replace(secret, "[REDACTED_SECRET]")
    patterns = (
        (r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*", "Bearer [REDACTED_SECRET]"),
        (r"\bgsk_[A-Za-z0-9_-]{12,}\b", "[REDACTED_SECRET]"),
        (r"(?i)\b(?:api[_-]?key|token|secret)\s*[:=]\s*\S+", "[REDACTED_SECRET]"),
        (r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[REDACTED_EMAIL]"),
        (r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d(?:[\s-]?\d){8}(?!\d)", "[REDACTED_PHONE]"),
        (r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[REDACTED_IP]"),
    )
    for pattern, replacement in patterns:
        redacted = re.sub(pattern, replacement, redacted)
    return redacted


def _prompt_evidence(user_prompt: str) -> List[Dict[str, Any]]:
    marker = "RETRIEVED AGRICULTURAL EVIDENCE (CURATED SOURCES):"
    if marker not in user_prompt or "\nFARMER QUERY:" not in user_prompt:
        return []
    section = user_prompt.split(marker, 1)[1].split("\nFARMER QUERY:", 1)[0]
    pattern = re.compile(
        r"\[Source (\d+): (.*?) \((.*?)\), Page (.*?), Crop: (.*?), "
        r"Regional scope: (.*?)\]\n(.*?)(?=\n\n\[Source \d+:|\n-+\n|\Z)",
        re.DOTALL,
    )
    return [
        {
            "rank": int(match.group(1)),
            "title": match.group(2),
            "source": match.group(3),
            "page": match.group(4),
            "crop": match.group(5),
            "regional_scope": match.group(6),
            "text": match.group(7).strip(),
        }
        for match in pattern.finditer(section)
    ]


def _evidence_identity(item: Dict[str, Any]) -> tuple:
    page = item.get("page")
    page = str(page).strip() if page is not None else "N/A"
    if page.isdigit():
        page = str(int(page))
    return (
        " ".join(str(item.get("source") or item.get("source_id") or "").split()),
        page,
        str(item.get("crop") or "").strip().casefold(),
        " ".join(str(item.get("text") or "").split()),
    )


def _weather_reason(query: str, intents: List[str], relevant: bool) -> str:
    if "irrigation" in intents:
        return "irrigation/water-management intent"
    if "weather" in intents:
        return "explicit weather intent"
    if relevant and re.search(r"\b(?:spray|spraying|foliar)\b", query, re.IGNORECASE):
        return "weather-dependent spraying question"
    if relevant:
        return "weather-dependent query wording"
    return "no detected weather-dependent intent or condition"


async def run_query(query: Dict[str, Any], execution_mode: str) -> Dict[str, Any]:
    started = time.perf_counter()
    llm_logger = logging.getLogger("app.services.llm_service")
    log_capture = ProviderLogCapture()
    llm_logger.addHandler(log_capture)
    row: Dict[str, Any] = {
        **query,
        "execution_mode": execution_mode,
        "configured_provider": settings.llm_provider,
        "groq_credential_configured": bool(settings.groq_api_key),
        "detected_crop": None,
        "detected_intent": None,
        "detected_intents": [],
        "detected_growth_stage": None,
        "detected_location": None,
        "retrieved_passages": [],
        "evidence_validation_status": None,
        "evidence_validation": None,
        "advisory": None,
        "recommendations": [],
        "weather": None,
        "weather_service_called": False,
        "weather_relevance_reason": None,
        "provider_method": None,
        "provider_fallback_reason": None,
        "provider_log_events": [],
        "raw_provider_response_redacted": None,
        "provider_grounding_diagnostics": None,
        "provider_http_failure": None,
        "execution_error": None,
    }
    provider_capture: Dict[str, Any] = {}
    original_groq_call = llm_service._call_groq

    async def capture_groq_call(system_prompt: str, user_prompt: str) -> str:
        provider_capture["prompt_evidence"] = _prompt_evidence(user_prompt)
        try:
            raw_response = await original_groq_call(system_prompt, user_prompt)
        except GroqUnavailableError as exc:
            provider_capture["http_failure"] = {
                "status_code": exc.status_code,
                "rate_limit_headers": dict(exc.response_headers),
                "provider_error": {
                    key: _redact_sensitive_text(value)
                    for key, value in exc.response_error.items()
                },
                "error": str(exc),
                "retry_performed": False,
            }
            raise
        provider_capture["raw_response"] = _redact_sensitive_text(raw_response)
        return raw_response

    try:
        request = AdvisoryRequest(query=query["query"])
        # Skip only synthetic interaction logging; retrieval, Groq and weather
        # still run through the same endpoint implementation used by the API.
        with patch.object(
            dataset_service, "log_interaction", return_value=None
        ), patch.object(llm_service, "_call_groq", capture_groq_call):
            if execution_mode == "explicit_fallback_test":
                with patch.object(settings, "llm_provider", "mock"):
                    response = await generate_advisory(request)
            else:
                response = await generate_advisory(request)
        data = response.model_dump(mode="json")
        trace = data.get("retrieval_trace") or {}
        evidence = (trace.get("evidence_validation") or {}).get("final_evidence", [])
        raw_provider_response = provider_capture.get("raw_response")
        if raw_provider_response is not None:
            evidence_claims = [
                {
                    "text": sentence.strip(),
                    "source_id": item.get("source"),
                    "title": item.get("title"),
                    "crop": item.get("crop"),
                    "page": item.get("page"),
                }
                for item in evidence
                for sentence in re.split(
                    r"(?<=[.!?])\s+", item.get("text") or ""
                )
                if sentence.strip()
            ]
            provider_capture["grounding_diagnostics"] = (
                LLMService._provider_response_diagnostics(
                    raw_provider_response,
                    evidence_claims,
                    evidence,
                )
            )
        evidence_by_ref: Dict[tuple, List[str]] = {}
        for item in evidence:
            evidence_by_ref.setdefault(
                (item.get("source"), item.get("page")), []
            ).append(_normalized(item.get("text", "")))
        recommendations = []
        for recommendation in data.get("recommendations", []):
            source = recommendation.get("supporting_evidence") or {}
            source_ref = (source.get("source_id"), source.get("page"))
            action = recommendation.get("action") or ""
            validated_passages = evidence_by_ref.get(source_ref, [])
            action_in_validated_passage = any(
                _normalized(action) in passage for passage in validated_passages
            )
            traceable = bool(
                source_ref in evidence_by_ref
                and action_in_validated_passage
            )
            recommendations.append({
                **recommendation,
                "traceability_check": {
                    "matches_final_validated_source_and_page": (
                        source_ref in evidence_by_ref
                    ),
                    "action_text_occurs_in_final_validated_passage": (
                        action_in_validated_passage
                    ),
                    "traceable": traceable,
                },
            })
        intents = data.get("intents", [])
        weather = data.get("weather")
        weather_called = weather is not None
        weather_network_attempted = bool(
            weather_called and (data.get("location") or "").strip()
        )
        weather_relevant = _weather_is_relevant(query["query"], intents)
        row.update({
            "detected_crop": data.get("crop"),
            "detected_intent": data.get("intent"),
            "detected_intents": intents,
            "detected_growth_stage": data.get("crop_stage"),
            "detected_location": data.get("location"),
            "retrieved_passages": passages_with_actual_ranks(trace),
            "evidence_validation_status": data.get("evidence_status"),
            "evidence_validation": trace.get("evidence_validation"),
            "advisory": data.get("advisory"),
            "recommendations": recommendations,
            "weather": ({
                key: value
                for key, value in weather.items()
                if key not in {"latitude", "longitude"}
            } if weather else None),
            "weather_service_called": weather_called,
            "weather_network_request_attempted": weather_network_attempted,
            "weather_data_available": (
                bool(weather.get("is_available")) if weather else False
            ),
            "weather_relevance_reason": _weather_reason(
                query["query"], intents, weather_relevant
            ),
            "provider_method": (
                trace.get("advisory_generation") or {}
            ).get("method"),
            "provider_fallback_reason": (
                trace.get("advisory_generation") or {}
            ).get("fallback_reason"),
            "provider_log_events": list(log_capture.messages),
            "raw_provider_response_redacted": raw_provider_response,
            "provider_prompt_evidence": provider_capture.get(
                "prompt_evidence", []
            ),
            "provider_prompt_matches_final_validated_evidence": (
                {
                    _evidence_identity(item)
                    for item in provider_capture.get("prompt_evidence", [])
                }
                == {
                    _evidence_identity(item)
                    for item in evidence
                }
                if provider_capture.get("prompt_evidence") is not None
                else None
            ),
            "provider_grounding_diagnostics": provider_capture.get(
                "grounding_diagnostics"
            ),
            "provider_http_failure": provider_capture.get("http_failure"),
            "advisory_state": data.get("advisory_state"),
            "evidence_grounded": data.get("evidence_grounded"),
        })
    except Exception as exc:
        row["execution_error"] = _safe_error(exc)
        row["provider_log_events"] = list(log_capture.messages)
        row["provider_http_failure"] = provider_capture.get("http_failure")
    finally:
        llm_logger.removeHandler(log_capture)

    row["execution_time_ms"] = round((time.perf_counter() - started) * 1000, 3)
    expected_intent = query.get("expected_intent")
    recommendations = row["recommendations"]
    passages = row["retrieved_passages"]
    validation = row.get("evidence_validation") or {}
    traceable_count = sum(
        item["traceability_check"]["traceable"] for item in recommendations
    )
    row["automated_review_signals"] = {
        "crop_detected_matches_query_design": (
            row["detected_crop"] == query["crop"]
            if row["execution_error"] is None else None
        ),
        "expected_intent_detected": (
            expected_intent in row["detected_intents"]
            if expected_intent else None
        ),
        "location_matches_query_design": (
            row["detected_location"] == query.get("expected_location")
            if row["execution_error"] is None else None
        ),
        "weather_call_matches_query_design": (
            row["weather_service_called"] == query["expected_weather_relevant"]
            if row["execution_error"] is None else None
        ),
        "all_recommendations_traceable": traceable_count == len(recommendations),
        "untraceable_recommendation_count": len(recommendations) - traceable_count,
        "retrieved_but_no_validated_evidence": bool(passages) and (
            row["evidence_validation_status"] == "insufficient"
        ),
        "supported_but_no_actionable_recommendations": (
            row["evidence_validation_status"] == "supported"
            and not recommendations
        ),
        "multiple_final_passages_but_at_most_one_action": (
            len(validation.get("final_evidence", [])) > 1
            and len(recommendations) <= 1
        ),
        "human_relevance_detail_safety_review": "needs_review",
    }
    return row


def _failure_report(
    rows: List[Dict[str, Any]],
    run_metadata: Dict[str, Any],
    results_filename: str,
) -> str:
    rejected_provider_responses = sum(
        row.get("provider_fallback_reason")
        == "Provider response contained claims outside validated evidence."
        for row in rows
    )
    multi_intent_bypasses = sum(
        row.get("provider_fallback_reason")
        == "Multiple intents use isolated deterministic synthesis."
        for row in rows
    )
    provider_api_failures = sum(
        any(
            re.search(
                r"\b(?:Groq unavailable|status code 4\d\d|timed out)\b",
                event,
                re.IGNORECASE,
            )
            for event in row.get("provider_log_events", [])
        )
        for row in rows
    )
    lines = [
        "# AgriIntel advisory quality review — findings",
        "",
        f"- Run timestamp: `{run_metadata['started_at']}`",
        f"- Execution mode: `{run_metadata['execution_mode']}`",
        f"- Configured provider: `{run_metadata['configured_provider']}`",
        f"- Groq credential present: `{run_metadata['groq_credential_configured']}`",
        f"- Local knowledge-base vectors: `{run_metadata['knowledge_base_vector_count']}`",
        f"- Executed successfully: {sum(row['execution_error'] is None for row in rows)}/{len(rows)}",
        f"- Groq responses accepted after grounding: {sum(row['provider_method'] == 'groq' for row in rows)}",
        f"- Groq responses rejected by the evidence guard: {rejected_provider_responses}",
        f"- Groq/API transport failures observed in logs: {provider_api_failures}",
        f"- Multi-intent deterministic bypasses: {multi_intent_bypasses}",
        f"- Weather service calls: {sum(row['weather_service_called'] for row in rows)}",
        f"- Weather network requests attempted: {sum(row.get('weather_network_request_attempted', False) for row in rows)}",
        f"- Weather results available: {sum(row.get('weather_data_available', False) for row in rows)}",
        "",
        "> The dataset contains query-design expectations, not verified relevance labels. "
        "Automated signals below identify cases for review; they are not human-verified accuracy claims.",
        "",
        "## Provider outcomes and execution failures",
        "",
    ]
    provider_rows = [
        row for row in rows
        if row["provider_log_events"] or row["execution_error"]
    ]
    if provider_rows:
        for row in provider_rows:
            events = " | ".join(row["provider_log_events"]) or str(row["execution_error"])
            lines.append(f"- **{row['query_id']}** — `{row['query']}` — {events}")
    else:
        lines.append("- None observed.")

    groups = [
        (
            "Query understanding mismatches",
            lambda row: row["automated_review_signals"]["expected_intent_detected"] is False,
            "The query-design intent was not present in the API's detected intents.",
        ),
        (
            "Crop extraction mismatches",
            lambda row: row["automated_review_signals"]["crop_detected_matches_query_design"] is False,
            "The API-selected crop differed from the crop named in this query.",
        ),
        (
            "Location extraction mismatches",
            lambda row: row["automated_review_signals"]["location_matches_query_design"] is False,
            "The extracted location differed from the explicit location (or no-location expectation) in the query design.",
        ),
        (
            "Weather relevance mismatches",
            lambda row: row["automated_review_signals"]["weather_call_matches_query_design"] is False,
            "Actual weather-service invocation disagreed with the query-design expectation.",
        ),
        (
            "Recommendations not traceable to final validated evidence",
            lambda row: row["automated_review_signals"]["untraceable_recommendation_count"] > 0,
            "At least one structured recommendation did not match a final validated source/page/passage.",
        ),
        (
            "Retrieved candidates rejected / insufficient evidence",
            lambda row: row["automated_review_signals"]["retrieved_but_no_validated_evidence"],
            "Retrieval returned candidates, but evidence validation marked the answer insufficient; inspect the saved passages and rejection reasons before calling this irrelevant retrieval or a validation defect.",
        ),
        (
            "Potential under-recommendation review cases",
            lambda row: row["automated_review_signals"]["multiple_final_passages_but_at_most_one_action"],
            "Multiple final evidence passages but at most one action were returned; distinct actionable content is not inferred automatically.",
        ),
        (
            "Supported evidence with no structured action",
            lambda row: row["automated_review_signals"]["supported_but_no_actionable_recommendations"],
            "Evidence coverage is supported but no structured action was returned; inspect whether passages are informative-only or an action was missed.",
        ),
    ]
    for title, predicate, explanation in groups:
        matching = [row for row in rows if predicate(row)]
        lines.extend(["", f"## {title}", ""])
        if not matching:
            lines.append("- None flagged.")
            continue
        lines.append(explanation)
        for row in matching:
            passage_refs = ", ".join(
                f"{item.get('source') or 'unknown'} p.{item.get('page') or 'N/A'}"
                for item in row["retrieved_passages"][:3]
            ) or "no final passage"
            lines.append(
                f"- **{row['query_id']}** — `{row['query']}` "
                f"(intent={row['detected_intents']}, status={row['evidence_validation_status']}, "
                f"passages={passage_refs}, recommendations={len(row['recommendations'])})."
            )

    lines.extend([
        "",
        "## Per-query review matrix",
        "",
        "| ID | Crop | Detected intent(s) | Stage | Evidence | Sources/pages | Actions | Weather call | Relevance / detail / safety |",
        "|---|---|---|---|---|---|---:|---|---|",
    ])
    for row in rows:
        sources = ", ".join(dict.fromkeys(
            f"{item.get('source') or 'unknown'} p.{item.get('page') or 'N/A'}"
            for item in row["retrieved_passages"]
        )) or "none"
        if len(sources) > 85:
            sources = sources[:82] + "..."
        review_signal = row["automated_review_signals"]
        relevance = (
            "intent aligned" if review_signal["expected_intent_detected"]
            else "intent mismatch" if review_signal["expected_intent_detected"] is False
            else "needs review"
        )
        lines.append(
            f"| {row['query_id']} | {row['crop']} | "
            f"{', '.join(row['detected_intents']) or 'none'} | "
            f"{row['detected_growth_stage'] or 'not detected'} | "
            f"{row['evidence_validation_status'] or 'error'} | {sources} | "
            f"{len(row['recommendations'])} | "
            f"{'called' if row['weather_service_called'] else 'not called'}"
            f"/{'available' if row.get('weather_data_available') else 'unavailable'} "
            f"({row['weather_relevance_reason']}) | {relevance}; detail/safety needs review |"
        )
    lines.extend([
        "",
        "No Recall@5, MRR, human relevance accuracy, or expert safety score is calculated. "
        "Per-query advisory text, passages, ranks, provider logs, weather observations, and "
        f"recommendation traceability checks are in `{results_filename}`.",
        "",
    ])
    return "\n".join(lines)


async def run_all(
    rows: List[Dict[str, Any]],
    execution_mode: str,
    output_prefix: str = "",
) -> List[Dict[str, Any]]:
    results = []
    mode_prefix = (
        "fallback_" if execution_mode == "explicit_fallback_test" else ""
    )
    result_path = OUT_DIR / f"{output_prefix}{mode_prefix}results.jsonl"
    with result_path.open("w", encoding="utf-8", newline="\n") as handle:
        for index, query in enumerate(rows, 1):
            result = await run_query(query, execution_mode)
            results.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{index}/{len(rows)}] {query['query_id']} "
                f"{result.get('evidence_validation_status') or 'ERROR'} "
                f"provider={result.get('provider_method') or 'n/a'} "
                f"weather={result.get('weather_service_called')} "
                f"time={result['execution_time_ms']:.0f}ms"
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fallback-only",
        action="store_true",
        help="Explicitly run the grounded mock/offline fallback as a separate test.",
    )
    parser.add_argument(
        "--query-id",
        action="append",
        help="Run selected IDs only; repeat to select multiple.",
    )
    parser.add_argument(
        "--output-prefix",
        default="",
        help="Prefix output files to preserve separate evaluation runs.",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]*", args.output_prefix):
        parser.error("--output-prefix may contain only letters, digits, '_' and '-'.")
    queries = read_queries()
    if args.query_id:
        requested = set(args.query_id)
        unknown = requested - {row["query_id"] for row in queries}
        if unknown:
            raise ValueError(f"Unknown query IDs: {', '.join(sorted(unknown))}")
        queries = [row for row in queries if row["query_id"] in requested]
    mode = (
        "explicit_fallback_test"
        if args.fallback_only
        else "configured_provider"
    )
    started_at = datetime.now(timezone.utc).isoformat()
    rows = asyncio.run(run_all(queries, mode, args.output_prefix))
    metadata = {
        "started_at": started_at,
        "execution_mode": mode,
        "configured_provider": (
            "mock (explicit fallback test)"
            if args.fallback_only else settings.llm_provider
        ),
        "groq_credential_configured": bool(settings.groq_api_key),
        "knowledge_base_vector_count": vector_store.count(),
        "query_count": len(rows),
        "completed_query_count": sum(row["execution_error"] is None for row in rows),
        "execution_failure_count": sum(row["execution_error"] is not None for row in rows),
        "groq_responses_accepted_after_grounding": sum(
            row["provider_method"] == "groq" for row in rows
        ),
        "groq_responses_rejected_by_grounder": sum(
            row.get("provider_fallback_reason")
            == "Provider response contained claims outside validated evidence."
            for row in rows
        ),
        "groq_api_transport_failures": sum(
            any(
                re.search(
                    r"\b(?:Groq unavailable|status code 4\d\d|timed out)\b",
                    event,
                    re.IGNORECASE,
                )
                for event in row.get("provider_log_events", [])
            )
            for row in rows
        ),
        "multi_intent_provider_bypasses": sum(
            row.get("provider_fallback_reason")
            == "Multiple intents use isolated deterministic synthesis."
            for row in rows
        ),
        "weather_service_call_count": sum(row["weather_service_called"] for row in rows),
        "weather_network_request_count": sum(
            row.get("weather_network_request_attempted", False) for row in rows
        ),
        "weather_data_available_count": sum(
            row.get("weather_data_available", False) for row in rows
        ),
        "crop_mismatch_ids": [
            row["query_id"] for row in rows
            if row["automated_review_signals"]["crop_detected_matches_query_design"] is False
        ],
        "intent_mismatch_ids": [
            row["query_id"] for row in rows
            if row["automated_review_signals"]["expected_intent_detected"] is False
        ],
        "location_mismatch_ids": [
            row["query_id"] for row in rows
            if row["automated_review_signals"]["location_matches_query_design"] is False
        ],
        "weather_mismatch_ids": [
            row["query_id"] for row in rows
            if row["automated_review_signals"]["weather_call_matches_query_design"] is False
        ],
        "recommendation_traceability_failures": [
            row["query_id"] for row in rows
            if row["automated_review_signals"]["untraceable_recommendation_count"] > 0
        ],
    }
    prefix = args.output_prefix + ("fallback_" if args.fallback_only else "")
    (OUT_DIR / f"{prefix}summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / f"{prefix}failure_report.md").write_text(
        _failure_report(rows, metadata, f"{prefix}results.jsonl"),
        encoding="utf-8",
    )
    with (OUT_DIR / f"{prefix}review_matrix.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        fields = [
            "query_id", "crop", "category", "query", "detected_crop",
            "detected_intents", "detected_growth_stage", "detected_location",
            "evidence_validation_status", "sources_pages", "recommendation_count",
            "recommendations_traceable", "weather_service_called",
            "weather_network_request_attempted", "weather_data_available",
            "weather_relevance_reason", "provider_method",
            "provider_fallback_reason", "relevance_detail_safety_review",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "query_id": row["query_id"],
                "crop": row["crop"],
                "category": row["category"],
                "query": row["query"],
                "detected_crop": row["detected_crop"],
                "detected_intents": ", ".join(row["detected_intents"]),
                "detected_growth_stage": row["detected_growth_stage"],
                "detected_location": row["detected_location"],
                "evidence_validation_status": row["evidence_validation_status"],
                "sources_pages": "; ".join(dict.fromkeys(
                    f"{p.get('source')} page {p.get('page')}"
                    for p in row["retrieved_passages"]
                )),
                "recommendation_count": len(row["recommendations"]),
                "recommendations_traceable": all(
                    rec["traceability_check"]["traceable"]
                    for rec in row["recommendations"]
                ),
                "weather_service_called": row["weather_service_called"],
                "weather_network_request_attempted": row.get(
                    "weather_network_request_attempted", False
                ),
                "weather_data_available": row.get("weather_data_available", False),
                "weather_relevance_reason": row["weather_relevance_reason"],
                "provider_method": row["provider_method"],
                "provider_fallback_reason": row["provider_fallback_reason"],
                "relevance_detail_safety_review": "needs_review",
            })
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
