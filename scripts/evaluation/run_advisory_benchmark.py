"""Evaluate real advisory requests against the current local AgriIntel index."""

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.api.advisory import generate_advisory
from app.core.config import settings
from app.core.schemas import AdvisoryRequest
from app.services.dataset_service import dataset_service


DEFAULT_BENCHMARK = ROOT_DIR / "evaluation" / "benchmark_queries.jsonl"
DEFAULT_ANNOTATIONS = ROOT_DIR / "evaluation" / "annotations.jsonl"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "evaluation"
TOP_K = 5
SUPPORTED_CROPS = ("rice", "cotton", "maize", "groundnut", "soybean")
SUPPORTED_CATEGORIES = {
    "irrigation",
    "fertilizer",
    "disease",
    "pest",
    "harvesting",
    "growth_stage",
}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def validate_benchmark(queries: List[Dict[str, Any]]) -> None:
    """Reject malformed or unbalanced query sets before making live calls."""
    ids = [row.get("query_id") for row in queries]
    if len(ids) != len(set(ids)) or any(not query_id for query_id in ids):
        raise ValueError("Benchmark query IDs must be present and unique.")
    counts = Counter(row.get("crop") for row in queries)
    if set(counts) != set(SUPPORTED_CROPS) or any(
        counts[crop] != 20 for crop in SUPPORTED_CROPS
    ):
        raise ValueError(
            "Benchmark must contain exactly 20 queries for each supported crop."
        )
    categories = Counter(row.get("category") for row in queries)
    if set(categories) != SUPPORTED_CATEGORIES:
        raise ValueError("Benchmark must cover the six required query categories.")
    for row in queries:
        if not all(row.get(field) for field in ("query", "growth_stage")):
            raise ValueError(f"{row.get('query_id')}: query and growth_stage are required.")


def validate_annotations(
    queries: List[Dict[str, Any]],
    annotations: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Load labels while keeping every unresolved judgment explicitly unreviewed."""
    query_ids = {row["query_id"] for row in queries}
    annotations_by_id = {row.get("query_id"): row for row in annotations}
    if len(annotations_by_id) != len(annotations):
        raise ValueError("Annotation query IDs must be unique.")
    if set(annotations_by_id) != query_ids:
        raise ValueError("Annotations must contain exactly one row per benchmark query.")
    for query_id, annotation in annotations_by_id.items():
        relevance_status = annotation.get("relevance_status", "needs_review")
        sufficiency = annotation.get(
            "expected_evidence_sufficiency", "needs_review"
        )
        if relevance_status not in {"reviewed", "needs_review"}:
            raise ValueError(f"{query_id}: invalid relevance_status.")
        if sufficiency not in {"supported", "partial", "insufficient", "needs_review"}:
            raise ValueError(f"{query_id}: invalid expected_evidence_sufficiency.")
        for passage in annotation.get("expected_relevant_passages", []):
            if (
                not passage.get("chunk_id")
                or passage.get("label") not in (0, 1, 2)
            ):
                raise ValueError(f"{query_id}: invalid reviewed passage judgment.")
    return annotations_by_id


def _candidate_map(candidates: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {
        candidate["chunk_id"]: candidate
        for candidate in candidates
        if candidate.get("chunk_id")
    }


def passages_with_actual_ranks(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Join final passage records to their actual rank/score at each retrieval stage."""
    passages = []
    for run in trace.get("retrieval_runs", []):
        semantic = _candidate_map(run.get("semantic_candidates", []))
        lexical = _candidate_map(run.get("lexical_candidates", []))
        fusion = _candidate_map(run.get("fusion_candidates", []))
        for final in run.get("final_candidates", []):
            chunk_id = final.get("chunk_id")
            if not chunk_id:
                continue
            semantic_candidate = semantic.get(chunk_id, {})
            lexical_candidate = lexical.get(chunk_id, {})
            fusion_candidate = fusion.get(chunk_id, {})
            passages.append({
                "intent": run.get("intent"),
                "chunk_id": chunk_id,
                "source": final.get("source"),
                "title": final.get("title"),
                "page": final.get("page"),
                "crop": final.get("crop"),
                "text": final.get("text"),
                "semantic_rank": semantic_candidate.get("rank"),
                "semantic_score": semantic_candidate.get("score"),
                "semantic_score_kind": semantic_candidate.get("score_kind"),
                "lexical_rank": lexical_candidate.get("rank"),
                "lexical_score": lexical_candidate.get("score"),
                "lexical_score_kind": lexical_candidate.get("score_kind"),
                "rrf_rank": fusion_candidate.get("rank"),
                "rrf_score": fusion_candidate.get("fusion_score"),
                "final_rank": final.get("final_rank"),
            })
    return passages


def compact_retrieval_runs(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Keep actual stage ranks and filtering counts without duplicating long traces."""
    compact_runs = []
    for run in trace.get("retrieval_runs", []):
        compact = {
            "intent": run.get("intent"),
            "retrieval_mode": run.get("retrieval_mode"),
            "metadata_filter": run.get("metadata_filter", {}),
            "rrf_k": run.get("rrf_k"),
        }
        for field in (
            "semantic_candidates",
            "lexical_candidates",
            "fusion_candidates",
        ):
            compact[field] = [
                {
                    key: candidate.get(key)
                    for key in (
                        "rank", "chunk_id", "source", "page", "score",
                        "score_kind", "fusion_score", "rerank_score",
                        "retrieval_pass",
                    )
                }
                for candidate in run.get(field, [])[:TOP_K]
            ]
            compact[field + "_count"] = len(run.get(field, []))
        decisions = Counter(
            (decision.get("stage"), decision.get("outcome"))
            for decision in run.get("filter_decisions", [])
        )
        compact["filter_decision_counts"] = {
            stage: {
                outcome: count
                for (decision_stage, outcome), count in decisions.items()
                if decision_stage == stage
            }
            for stage, _ in decisions
        }
        compact_runs.append(compact)
    return compact_runs


def calculate_reviewed_retrieval_metrics(
    retrieved_chunk_ids: List[str],
    annotation: Dict[str, Any],
) -> Optional[Dict[str, float]]:
    """Compute Recall@5/MRR@5 only from complete, reviewed relevance judgments."""
    if (
        annotation.get("relevance_status") != "reviewed"
        or annotation.get("relevance_complete") is not True
    ):
        return None
    relevant_ids = {
        passage["chunk_id"]
        for passage in annotation.get("expected_relevant_passages", [])
        if passage.get("label", 0) > 0
    }
    if not relevant_ids:
        return None
    top_ids = retrieved_chunk_ids[:TOP_K]
    relevant_positions = [
        rank
        for rank, chunk_id in enumerate(top_ids, 1)
        if chunk_id in relevant_ids
    ]
    return {
        "recall_at_5": len(relevant_positions) / len(relevant_ids),
        "mrr_at_5": 1 / relevant_positions[0] if relevant_positions else 0.0,
    }


def _safe_error(exc: Exception) -> Dict[str, str]:
    message = str(exc)
    for secret_name in (
        "gemini_api_key",
        "openai_api_key",
        "groq_api_key",
    ):
        secret = getattr(settings, secret_name, None)
        if secret:
            message = message.replace(secret, "[REDACTED]")
    message = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+",
        r"\1[REDACTED]",
        message,
    )
    return {"type": type(exc).__name__, "message": message[:500]}


def _metrics_summary(
    rows: List[Dict[str, Any]],
    annotations: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    retrieval_metrics = []
    sufficiency_reviewed = []
    for row in rows:
        annotation = annotations[row["query_id"]]
        metrics = calculate_reviewed_retrieval_metrics(
            [passage["chunk_id"] for passage in row["retrieved_passages"]],
            annotation,
        )
        if metrics is not None:
            retrieval_metrics.append(metrics)
        expected = annotation.get("expected_evidence_sufficiency")
        if expected in {"supported", "partial", "insufficient"}:
            sufficiency_reviewed.append({
                "expected": expected,
                "actual": row.get("evidence_validation_status"),
                "match": expected == row.get("evidence_validation_status"),
            })
    return {
        "query_count": len(rows),
        "completed_query_count": sum(row.get("execution_error") is None for row in rows),
        "retrieved_query_count": sum(bool(row["retrieved_passages"]) for row in rows),
        "execution_failure_count": sum(row.get("execution_error") is not None for row in rows),
        "provider_fallback_count": sum(
            (row.get("advisory_generation") or {}).get("fallback_reason")
            == "Configured provider failed or returned an invalid response."
            for row in rows
        ),
        "relevance_reviewed_query_count": len(retrieval_metrics),
        "relevance_unreviewed_query_count": sum(
            annotations[row["query_id"]].get("relevance_status") != "reviewed"
            or annotations[row["query_id"]].get("relevance_complete") is not True
            for row in rows
        ),
        "recall_at_5": (
            statistics.mean(metric["recall_at_5"] for metric in retrieval_metrics)
            if retrieval_metrics else None
        ),
        "mrr_at_5": (
            statistics.mean(metric["mrr_at_5"] for metric in retrieval_metrics)
            if retrieval_metrics else None
        ),
        "evidence_sufficiency_reviewed_query_count": len(sufficiency_reviewed),
        "evidence_sufficiency_unreviewed_query_count": (
            len(rows) - len(sufficiency_reviewed)
        ),
        "evidence_sufficiency_accuracy": (
            statistics.mean(item["match"] for item in sufficiency_reviewed)
            if sufficiency_reviewed else None
        ),
        "evidence_sufficiency_comparisons": sufficiency_reviewed,
    }


def _report_markdown(
    result: Dict[str, Any],
    rows: List[Dict[str, Any]],
    annotations: Dict[str, Dict[str, Any]],
) -> str:
    summary = result["summary"]
    lines = [
        "# AgriIntel AI advisory benchmark",
        "",
        f"- Run: `{result['run_started_at']}`",
        f"- Local knowledge-base vectors: {result['knowledge_base_vector_count']}",
        f"- Advisory provider configured: `{result['configured_provider']}`",
        f"- Queries executed: {summary['completed_query_count']}/{summary['query_count']}",
        f"- Queries with final retrieved passages: {summary['retrieved_query_count']}/{summary['query_count']}",
        f"- Execution failures: {summary['execution_failure_count']}",
        f"- Configured-provider fallbacks: {summary['provider_fallback_count']}",
        "",
        "## Reviewed-label metrics",
        "",
    ]
    if summary["relevance_reviewed_query_count"]:
        lines.extend([
            f"- Recall@5: {summary['recall_at_5']:.4f}",
            f"- MRR@5: {summary['mrr_at_5']:.4f}",
        ])
    else:
        lines.append("- Recall@5 and MRR@5: not calculated (no complete reviewed relevance labels).")
    if summary["evidence_sufficiency_reviewed_query_count"]:
        lines.append(
            "- Evidence-sufficiency accuracy: "
            f"{summary['evidence_sufficiency_accuracy']:.4f}"
        )
    else:
        lines.append(
            "- Evidence-sufficiency comparison: not calculated "
            "(no reviewed sufficiency labels)."
        )
    lines.extend([
        f"- Unreviewed relevance judgments: {summary['relevance_unreviewed_query_count']}",
        f"- Unreviewed sufficiency judgments: {summary['evidence_sufficiency_unreviewed_query_count']}",
        "",
        "## Per-crop outcomes",
        "",
        "| Crop | Executed | Retrieved | Insufficient evidence | Errors |",
        "|---|---:|---:|---:|---:|",
    ])
    for crop in SUPPORTED_CROPS:
        crop_rows = [row for row in rows if row["crop"] == crop]
        lines.append(
            f"| {crop} | {sum(row['execution_error'] is None for row in crop_rows)}"
            f"/{len(crop_rows)} | {sum(bool(row['retrieved_passages']) for row in crop_rows)}"
            f" | {sum(row.get('evidence_validation_status') == 'insufficient' for row in crop_rows)}"
            f" | {sum(row['execution_error'] is not None for row in crop_rows)} |"
        )
    lines.extend([
        "",
        "## Cases needing review",
        "",
        "The cases below are observed pipeline outcomes, not human-verified relevance failures. "
        "All labels currently marked `needs_review` are excluded from benchmark metrics.",
        "",
    ])
    cases = _review_cases(rows)
    if not cases:
        lines.append("No execution errors or insufficient-evidence outcomes were observed.")
    else:
        for row in cases:
            candidates = row["retrieved_passages"]
            ref = (
                f"{candidates[0].get('source')} page {candidates[0].get('page')}"
                if candidates else "no final passage"
            )
            reason = (
                row["execution_error"]["type"]
                if row["execution_error"]
                else f"evidence status: {row.get('evidence_validation_status')}"
            )
            lines.append(
                f"- **{row['query_id']} ({row['crop']})** — {row['query']} "
                f"({reason}; {ref}). Annotation: "
                f"{annotations[row['query_id']].get('expected_evidence_sufficiency')}."
            )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "Retrieval and advisory responses were generated by the current API endpoint and local "
        "knowledge-base index. The runner suppresses only interaction-database writes; it does "
        "not mock retrieval or advisory generation. No ground-truth labels were inferred from "
        "model output.",
        "",
    ])
    return "\n".join(lines)


def _review_cases(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return at most one highest-severity observed case per crop for review."""
    cases = []
    severity = {
        "error": 4,
        "insufficient": 3,
        "partial": 2,
    }
    for crop in SUPPORTED_CROPS:
        crop_rows = [row for row in rows if row["crop"] == crop]
        candidates = [
            row for row in crop_rows
            if row["execution_error"]
            or row.get("evidence_validation_status") in {"insufficient", "partial"}
        ]
        if not candidates:
            continue
        candidates.sort(
            key=lambda row: (
                severity["error"] if row["execution_error"]
                else severity.get(row.get("evidence_validation_status"), 0),
                -len(row["retrieved_passages"]),
            ),
            reverse=True,
        )
        cases.append(candidates[0])
    return cases


async def _run_query(
    query: Dict[str, Any],
    annotation: Dict[str, Any],
) -> Dict[str, Any]:
    started = time.perf_counter()
    row: Dict[str, Any] = {
        "query_id": query["query_id"],
        "crop": query["crop"],
        "category": query["category"],
        "query": query["query"],
        "requested_growth_stage": query.get("growth_stage"),
        "retrieved_passages": [],
        "sources": [],
        "evidence_validation_status": None,
        "advisory_state": None,
        "advisory": None,
        "advisory_generation": None,
        "execution_error": None,
    }
    try:
        from app.api.advisory import generate_advisory

        request = AdvisoryRequest(
            query=query["query"],
            crop=query["crop"],
            crop_stage=query.get("growth_stage"),
        )
        # Use the real endpoint pipeline and top-5 retrieval, but avoid mutating
        # the farmer-interaction database with synthetic benchmark requests.
        with patch.object(settings, "default_top_k", TOP_K):
            with patch.object(dataset_service, "log_interaction", return_value=None):
                response = await generate_advisory(request)
        response_data = response.model_dump(mode="json")
        trace = response_data.get("retrieval_trace") or {}
        row.update({
            "detected_intent": response_data.get("intent"),
            "detected_intents": response_data.get("intents", []),
            "detected_growth_stage": response_data.get("crop_stage"),
            "retrieved_passages": passages_with_actual_ranks(trace),
            "sources": [
                source for source in response_data.get("sources", [])
            ],
            "evidence_validation_status": response_data.get("evidence_status"),
            "evidence_validation": trace.get("evidence_validation"),
            "advisory_state": response_data.get("advisory_state"),
            "evidence_grounded": response_data.get("evidence_grounded"),
            "advisory": response_data.get("advisory"),
            "advisory_generation": trace.get("advisory_generation"),
            "retrieval_runs": compact_retrieval_runs(trace),
            "weather": response_data.get("weather"),
        })
    except Exception as exc:
        row["execution_error"] = _safe_error(exc)
    row["execution_time_ms"] = round((time.perf_counter() - started) * 1000, 3)
    row["retrieved_passage_count"] = len(row["retrieved_passages"])
    row["annotation_status"] = {
        "relevance": annotation.get("relevance_status", "needs_review"),
        "evidence_sufficiency": annotation.get(
            "expected_evidence_sufficiency", "needs_review"
        ),
    }
    row["reviewed_retrieval_metrics"] = calculate_reviewed_retrieval_metrics(
        [passage["chunk_id"] for passage in row["retrieved_passages"]],
        annotation,
    )
    expected_sufficiency = annotation.get("expected_evidence_sufficiency")
    row["evidence_sufficiency_match"] = (
        expected_sufficiency == row["evidence_validation_status"]
        if expected_sufficiency in {"supported", "partial", "insufficient"}
        and row["evidence_validation_status"] is not None
        else None
    )
    return row


async def run_benchmark(
    queries: List[Dict[str, Any]],
    annotations: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for index, query in enumerate(queries, 1):
            row = await _run_query(query, annotations[query["query_id"]])
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{index}/{len(queries)}] {query['query_id']} "
                f"{row.get('evidence_validation_status') or 'ERROR'} "
                f"{row['execution_time_ms']:.0f}ms "
                f"passages={row['retrieved_passage_count']}"
            )
    return rows, _metrics_summary(rows, annotations)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--query-id",
        action="append",
        help="Run selected query ID(s); repeat this option to select several.",
    )
    args = parser.parse_args(argv)
    queries = _read_jsonl(args.benchmark)
    validate_benchmark(queries)
    annotations = validate_annotations(
        queries, _read_jsonl(args.annotations)
    )
    if args.query_id:
        requested = set(args.query_id)
        unknown = requested - {query["query_id"] for query in queries}
        if unknown:
            raise ValueError(f"Unknown query IDs: {', '.join(sorted(unknown))}")
        queries = [query for query in queries if query["query_id"] in requested]
    run_started_at = datetime.now(timezone.utc).isoformat()
    result_path = args.output_dir / "advisory_results.jsonl"
    rows, summary = asyncio.run(
        run_benchmark(queries, annotations, result_path)
    )
    from app.rag.vector_store import vector_store
    from app.services.llm_service import llm_service

    report_data = {
        "run_started_at": run_started_at,
        "benchmark_path": str(args.benchmark.resolve()),
        "annotations_path": str(args.annotations.resolve()),
        "result_path": str(result_path.resolve()),
        "configured_provider": llm_service.provider,
        "knowledge_base_vector_count": vector_store.count(),
        "summary": summary,
        "queries": rows,
    }
    report_path = args.output_dir / "advisory_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        _report_markdown(report_data, rows, annotations),
        encoding="utf-8",
    )
    print(json.dumps({
        "query_count": summary["query_count"],
        "completed_query_count": summary["completed_query_count"],
        "retrieved_query_count": summary["retrieved_query_count"],
        "execution_failure_count": summary["execution_failure_count"],
        "provider_fallback_count": summary["provider_fallback_count"],
        "relevance_reviewed_query_count": summary["relevance_reviewed_query_count"],
        "evidence_sufficiency_reviewed_query_count": (
            summary["evidence_sufficiency_reviewed_query_count"]
        ),
        "result_path": str(result_path.resolve()),
        "report_path": str(report_path.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
