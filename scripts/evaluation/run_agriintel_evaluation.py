"""Run a reproducible five-crop retrieval and offline advisory evaluation."""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.config import settings
from app.core.schemas import RetrievedChunk, WeatherContext
from app.services.embedding_service import embedding_service
from app.services.llm_service import llm_service
from app.services.query_service import query_service
from app.services.retrieval_service import retrieval_service
from app.rag.vector_store import vector_store


TOP_K = 5
DEFAULT_TRIALS = 3
ANNOTATION_FIELDS = [
    "query_id",
    "query",
    "crop",
    "intent",
    "growth_stage",
    "chunk_id",
    "source_document",
    "page",
    "passage_text",
    "retrieved_by_configurations",
    "final_relevance_label",
    "label_provenance",
    "previous_final_review_notes",
    "reviewer_1_label",
    "reviewer_1_notes",
    "reviewer_2_label",
    "reviewer_2_notes",
    "adjudication_notes",
]

CONFIGURATIONS = {
    "A_semantic_baseline": {
        "mode": "baseline",
        "crop_filter": False,
        "intent_filter": False,
        "growth_stage": False,
        "hybrid_rrf": False,
    },
    "B_semantic_crop_aware": {
        "mode": "enhanced",
        "crop_filter": True,
        "intent_filter": False,
        "growth_stage": False,
        "hybrid_rrf": False,
    },
    "C_semantic_crop_intent_stage": {
        "mode": "enhanced",
        "crop_filter": True,
        "intent_filter": True,
        "growth_stage": True,
        "hybrid_rrf": False,
    },
    "D_current_hybrid_RRF": {
        "mode": "enhanced",
        "crop_filter": True,
        "intent_filter": True,
        "growth_stage": True,
        "hybrid_rrf": True,
    },
    "E_lexical_only": {
        "mode": "lexical",
        "crop_filter": False,
        "intent_filter": False,
        "growth_stage": False,
        "hybrid_rrf": False,
    },
}

CSV_FIELDS = [
    "query_id",
    "configuration",
    "crop",
    "intent",
    "growth_stage",
    "query",
    "top_k",
    "retrieved_chunk_ids",
    "retrieved_count",
    "empty_result",
    "latency_trials_ms",
    "mean_retrieval_latency_ms",
    "sd_retrieval_latency_ms",
    "retrieval_ranking_stable",
    "retrieved_final_labeled_count",
    "known_relevant_hits",
    "query_pool_complete",
    "metrics_status",
    "mrr_at_5",
    "recall_at_5",
    "precision_at_5",
    "current_advisory_state",
    "current_evidence_status",
    "current_evidence_grounded",
    "mock_synthesis_latency_trials_ms",
    "mean_mock_synthesis_latency_ms",
    "sd_mock_synthesis_latency_ms",
    "local_pipeline_latency_trials_ms",
    "mean_local_pipeline_latency_ms",
    "sd_local_pipeline_latency_ms",
]


def _normalize_text(value: Optional[str]) -> str:
    return " ".join((value or "").split()).casefold()


def _mean(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    return round(statistics.mean(values), 3) if values else None


def _sd(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    if len(values) < 2:
        return 0.0 if values else None
    return round(statistics.stdev(values), 3)


def _timing_summary(values: Iterable[float]) -> Dict[str, Any]:
    timings = list(values)
    return {
        "trial_observations": len(timings),
        "mean_ms": _mean(timings),
        "sample_standard_deviation_ms": _sd(timings),
    }


def _retrieve(
    query: Dict[str, Any],
    configuration: str,
) -> List[RetrievedChunk]:
    controls = CONFIGURATIONS[configuration]
    if controls["mode"] == "lexical":
        return retrieval_service._lexical_search(
            query=query["query"],
            crop=None,
            top_k=TOP_K,
        )

    return retrieval_service.retrieve(
        query=query["query"],
        crop=query["crop"] if controls["crop_filter"] else None,
        top_k=TOP_K,
        intent=query["intent"] if controls["intent_filter"] else None,
        growth_stage=(
            query.get("growth_stage") if controls["growth_stage"] else None
        ),
        mode=controls["mode"],
        rerank=False,
        hybrid=controls["hybrid_rrf"],
    )


def _load_existing_final_labels(
    reviews_path: Path,
    benchmark_queries: Dict[str, Dict[str, Any]],
    live_chunks: List[RetrievedChunk],
) -> Tuple[Dict[Tuple[str, str], Dict[str, str]], Dict[str, int]]:
    live_text_index: Dict[Tuple[str, str], List[RetrievedChunk]] = defaultdict(list)
    for chunk in live_chunks:
        live_text_index[(chunk.crop, _normalize_text(chunk.text))].append(chunk)

    labels: Dict[Tuple[str, str], Dict[str, str]] = {}
    stats = {
        "source_rows": 0,
        "finalized_rows": 0,
        "reused_rows": 0,
        "outside_benchmark_rows": 0,
    }
    if not reviews_path.exists():
        return labels, stats

    with reviews_path.open("r", newline="", encoding="utf-8-sig") as handle:
        review_rows = list(csv.DictReader(handle))
    stats["source_rows"] = len(review_rows)

    for review in review_rows:
        label_text = (review.get("final_relevance_label") or "").strip()
        if not label_text:
            continue
        if label_text not in {"0", "1", "2"}:
            raise ValueError(
                f"Invalid finalized label {label_text!r} in {reviews_path}."
            )
        stats["finalized_rows"] += 1

        query_id = (review.get("query_id") or "").strip()
        benchmark_query = benchmark_queries.get(query_id)
        if benchmark_query is None:
            stats["outside_benchmark_rows"] += 1
            continue
        if (
            _normalize_text(review.get("query"))
            != _normalize_text(benchmark_query["query"])
            or review.get("crop") != benchmark_query.get("crop")
        ):
            raise ValueError(
                f"Existing human label {query_id} does not match the benchmark query/crop."
            )

        matching_chunks = live_text_index.get(
            (review["crop"], _normalize_text(review.get("passage_text"))),
            [],
        )
        unique_ids = {chunk.chunk_id for chunk in matching_chunks if chunk.chunk_id}
        if len(unique_ids) != 1:
            raise ValueError(
                f"Cannot map finalized human passage for {query_id} to one live chunk "
                f"(matched {len(unique_ids)} IDs); label was not imported."
            )
        chunk_id = next(iter(unique_ids))
        key = (query_id, chunk_id)
        existing = labels.get(key)
        if existing and existing["final_relevance_label"] != label_text:
            raise ValueError(f"Conflicting finalized human labels for {query_id}/{chunk_id}.")
        if existing is None:
            labels[key] = {
                "final_relevance_label": label_text,
                "previous_final_review_notes": (
                    review.get("reviewer_notes") or ""
                ),
            }
            stats["reused_rows"] += 1

    return labels, stats


def _candidate_pool(
    benchmark: List[Dict[str, Any]],
    rankings: Dict[Tuple[str, str], Dict[str, Any]],
    existing_labels: Dict[Tuple[str, str], Dict[str, str]],
    live_chunks: List[RetrievedChunk],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    queries_by_id = {query["query_id"]: query for query in benchmark}
    live_chunks_by_id = {chunk.chunk_id: chunk for chunk in live_chunks}
    pool: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for query in benchmark:
        query_id = query["query_id"]
        for configuration in CONFIGURATIONS:
            ranking = rankings[(query_id, configuration)]
            for trial_chunks in ranking["trial_chunks"]:
                for rank, chunk in enumerate(trial_chunks, start=1):
                    if not chunk.chunk_id:
                        continue
                    key = (query_id, chunk.chunk_id)
                    candidate = pool.setdefault(
                        key,
                        {
                            "query": query,
                            "chunk": chunk,
                            "retrieved_by": set(),
                            "rank_by_configuration": {},
                        },
                    )
                    candidate["retrieved_by"].add(configuration)
                    candidate["rank_by_configuration"].setdefault(
                        configuration, rank
                    )

    for (query_id, chunk_id), _label in existing_labels.items():
        if (query_id, chunk_id) in pool:
            continue
        query = queries_by_id[query_id]
        chunk = live_chunks_by_id.get(chunk_id)
        if chunk is None:
            raise ValueError(
                f"Previously reviewed chunk {chunk_id} is absent from the live index."
            )
        pool[(query_id, chunk_id)] = {
            "query": query,
            "chunk": chunk,
            "retrieved_by": set(),
            "rank_by_configuration": {},
        }

    return pool


def _read_annotation_sheet(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    if not path.exists():
        return [], list(ANNOTATION_FIELDS)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    required = {"query_id", "chunk_id", "final_relevance_label"}
    if not required.issubset(fields):
        raise ValueError(
            f"Existing annotation sheet is missing required columns: "
            f"{', '.join(sorted(required - set(fields)))}"
        )
    return rows, list(dict.fromkeys(fields + ANNOTATION_FIELDS))


def _write_annotation_sheet(
    path: Path,
    pool: Dict[Tuple[str, str], Dict[str, Any]],
    existing_labels: Dict[Tuple[str, str], Dict[str, str]],
) -> List[Dict[str, str]]:
    prior_rows, fields = _read_annotation_sheet(path)
    prior_by_key: Dict[Tuple[str, str], Dict[str, str]] = {}
    for row in prior_rows:
        key = (row.get("query_id", ""), row.get("chunk_id", ""))
        if key in prior_by_key:
            raise ValueError(f"Duplicate row in existing annotation sheet: {key}.")
        prior_by_key[key] = row

    merged: Dict[Tuple[str, str], Dict[str, str]] = dict(prior_by_key)
    for key, candidate in pool.items():
        query = candidate["query"]
        chunk = candidate["chunk"]
        base = {
            "query_id": query["query_id"],
            "query": query["query"],
            "crop": query["crop"],
            "intent": query.get("intent", ""),
            "growth_stage": query.get("growth_stage", ""),
            "chunk_id": chunk.chunk_id or "",
            "source_document": chunk.source or "",
            "page": "" if chunk.page is None else str(chunk.page),
            "passage_text": chunk.text,
            "retrieved_by_configurations": json.dumps(
                sorted(candidate["retrieved_by"])
            ),
            "final_relevance_label": "",
            "label_provenance": "",
            "previous_final_review_notes": "",
            "reviewer_1_label": "",
            "reviewer_1_notes": "",
            "reviewer_2_label": "",
            "reviewer_2_notes": "",
            "adjudication_notes": "",
        }
        row = dict(base)
        existing = merged.get(key)
        if existing is not None:
            row.update(existing)
            old_configs = set()
            try:
                old_configs = set(
                    json.loads(existing.get("retrieved_by_configurations") or "[]")
                )
            except json.JSONDecodeError:
                old_configs = set()
            row["retrieved_by_configurations"] = json.dumps(
                sorted(old_configs | candidate["retrieved_by"])
            )

        prior = existing_labels.get(key)
        if prior:
            old_label = (row.get("final_relevance_label") or "").strip()
            new_label = prior["final_relevance_label"]
            if old_label and old_label != new_label:
                raise ValueError(
                    f"Existing annotation conflicts with prior finalized label for {key}."
                )
            if not old_label:
                row["final_relevance_label"] = new_label
                row["label_provenance"] = (
                    "pilot_annotation_human_review.csv:final_relevance_label "
                    "(exact passage and query match)"
                )
            if not row.get("previous_final_review_notes"):
                row["previous_final_review_notes"] = prior[
                    "previous_final_review_notes"
                ]
        merged[key] = row

    rows = list(merged.values())
    rows.sort(key=lambda row: (row.get("query_id", ""), row.get("chunk_id", "")))
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(path, fields, rows)
    return rows


def _atomic_write_csv(
    path: Path,
    fields: List[str],
    rows: List[Dict[str, Any]],
) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8-sig",
        dir=path.parent,
        prefix=path.stem + "_",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, path)


def _final_labels_by_query(
    annotation_rows: List[Dict[str, str]],
) -> Dict[str, Dict[str, int]]:
    labels: Dict[str, Dict[str, int]] = defaultdict(dict)
    for row in annotation_rows:
        label_text = (row.get("final_relevance_label") or "").strip()
        if not label_text:
            continue
        if label_text not in {"0", "1", "2"}:
            raise ValueError(
                f"Invalid final label for {row.get('query_id')}/{row.get('chunk_id')}."
            )
        query_id = row["query_id"]
        chunk_id = row["chunk_id"]
        label = int(label_text)
        previous = labels[query_id].get(chunk_id)
        if previous is not None and previous != label:
            raise ValueError(f"Conflicting annotation labels for {query_id}/{chunk_id}.")
        labels[query_id][chunk_id] = label
    return labels


def _query_pool_status(
    benchmark: List[Dict[str, Any]],
    pool: Dict[Tuple[str, str], Dict[str, Any]],
    labels: Dict[str, Dict[str, int]],
) -> Dict[str, Dict[str, Any]]:
    status = {}
    for query in benchmark:
        query_id = query["query_id"]
        candidate_ids = {
            chunk_id
            for candidate_query_id, chunk_id in pool
            if candidate_query_id == query_id
        }
        judged_ids = set(labels.get(query_id, {}))
        status[query_id] = {
            "pool_size": len(candidate_ids),
            "pool_chunk_ids": candidate_ids,
            "judged_pool_pairs": len(candidate_ids & judged_ids),
            "unjudged_pool_pairs": len(candidate_ids - judged_ids),
            "complete": bool(candidate_ids) and candidate_ids.issubset(judged_ids),
            "relevant_ids": {
                chunk_id
                for chunk_id in candidate_ids & judged_ids
                if labels[query_id][chunk_id] > 0
            },
        }
    return status


def calculate_query_metrics(
    retrieved_ids: List[str],
    relevance_labels: Dict[str, int],
    top_k: int = TOP_K,
) -> Optional[Dict[str, float]]:
    """Calculate binary metrics from final human labels only; labels 1 and 2 are relevant."""
    if not relevance_labels or any(
        label not in (0, 1, 2) for label in relevance_labels.values()
    ):
        return None
    relevant_ids = {
        chunk_id for chunk_id, label in relevance_labels.items() if label > 0
    }
    if not relevant_ids:
        return None
    top_ids = retrieved_ids[:top_k]
    hits = [chunk_id for chunk_id in top_ids if chunk_id in relevant_ids]
    first_rank = next(
        (
            rank
            for rank, chunk_id in enumerate(top_ids, start=1)
            if chunk_id in relevant_ids
        ),
        None,
    )
    return {
        "mrr_at_5": 1.0 / first_rank if first_rank else 0.0,
        "recall_at_5": len(set(hits)) / len(relevant_ids),
        "precision_at_5": len(set(hits)) / top_k,
    }


def _macro_metrics(rows: List[Dict[str, float]]) -> Optional[Dict[str, float]]:
    if not rows:
        return None
    return {
        metric: round(statistics.mean(row[metric] for row in rows), 6)
        for metric in ("mrr_at_5", "recall_at_5", "precision_at_5")
    }


async def _run_local_advisory_trial(
    item: Dict[str, Any],
) -> Dict[str, Any]:
    """Run core advisory services offline; no network weather or persistence."""
    started = time.perf_counter()
    crop, intent, stage = query_service.extract_context(
        query=item["query"],
        explicit_crop=item["crop"],
        explicit_stage=item.get("growth_stage"),
    )
    intents = query_service.extract_intents(item["query"])
    chunks = retrieval_service.retrieve(
        query=item["query"],
        crop=crop,
        top_k=settings.default_top_k,
        intent=intent,
        intents=intents,
        growth_stage=stage,
        location=None,
        rerank=False,
        hybrid=True,
    )
    retrieval_finished = time.perf_counter()
    weather = WeatherContext(
        location="Not specified",
        is_available=False,
        note="Benchmark has no location; weather network calls are excluded.",
    )
    advisory, sources, grounded = await llm_service.generate_advisory(
        query=item["query"],
        crop=crop or item["crop"],
        location=None,
        weather=weather,
        chunks=chunks,
        crop_stage=stage,
        intent=intent,
        intents=intents,
    )
    generation_finished = time.perf_counter()
    coverage_intents = intents or [intent]
    supported, unsupported = llm_service.intent_coverage(
        query=item["query"],
        crop=crop or item["crop"],
        location=None,
        chunks=chunks,
        crop_stage=stage,
        intents=coverage_intents,
    )
    if unsupported and supported:
        evidence_status = "partial"
    elif unsupported:
        evidence_status = "insufficient"
    else:
        evidence_status = "supported"
    if grounded and supported:
        advisory_state = "evidence_supported"
    elif supported or sources:
        advisory_state = "limited_evidence_precaution"
    else:
        advisory_state = "no_safe_recommendation"
    finished = time.perf_counter()
    return {
        "retrieval_ms": (retrieval_finished - started) * 1000,
        "mock_synthesis_ms": (generation_finished - retrieval_finished) * 1000,
        "local_pipeline_ms": (finished - started) * 1000,
        "advisory_state": advisory_state,
        "evidence_status": evidence_status,
        "evidence_grounded": grounded,
        "source_count": len(sources),
        "supported_intents": supported,
        "unsupported_intents": unsupported,
        "advisory": advisory,
        "retrieved_ids": [chunk.chunk_id for chunk in chunks if chunk.chunk_id],
    }


def _query_metrics_row(
    query: Dict[str, Any],
    configuration: str,
    ranking: Dict[str, Any],
    pool_status: Dict[str, Any],
    labels: Dict[str, Dict[str, int]],
    local_advisory: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    query_id = query["query_id"]
    query_labels = labels.get(query_id, {})
    retrieval_ids = ranking["retrieved_ids"]
    known_labeled_count = sum(chunk_id in query_labels for chunk_id in retrieval_ids)
    known_positive_hits = sum(
        query_labels.get(chunk_id, 0) > 0 for chunk_id in retrieval_ids
    )
    query_metrics = None
    metrics_status = "awaiting_human_annotation"
    if pool_status["complete"]:
        pool_labels = {
            chunk_id: query_labels[chunk_id]
            for chunk_id in pool_status["pool_chunk_ids"]
            if chunk_id in query_labels
        }
        query_metrics = calculate_query_metrics(retrieval_ids, pool_labels)
        if pool_status["relevant_ids"]:
            metrics_status = "query_pool_complete"
        else:
            metrics_status = "complete_pool_no_relevant_passage"
    row: Dict[str, Any] = {
        "query_id": query_id,
        "configuration": configuration,
        "crop": query["crop"],
        "intent": query.get("intent", ""),
        "growth_stage": query.get("growth_stage", ""),
        "query": query["query"],
        "top_k": TOP_K,
        "retrieved_chunk_ids": json.dumps(retrieval_ids),
        "retrieved_count": len(retrieval_ids),
        "empty_result": not retrieval_ids,
        "latency_trials_ms": json.dumps(ranking["latencies_ms"]),
        "mean_retrieval_latency_ms": ranking["latency_mean_ms"],
        "sd_retrieval_latency_ms": ranking["latency_sd_ms"],
        "retrieval_ranking_stable": ranking["stable"],
        "retrieved_final_labeled_count": known_labeled_count,
        "known_relevant_hits": known_positive_hits,
        "query_pool_complete": pool_status["complete"],
        "metrics_status": metrics_status,
        "mrr_at_5": "" if query_metrics is None else query_metrics["mrr_at_5"],
        "recall_at_5": "" if query_metrics is None else query_metrics["recall_at_5"],
        "precision_at_5": "" if query_metrics is None else query_metrics["precision_at_5"],
        "current_advisory_state": "",
        "current_evidence_status": "",
        "current_evidence_grounded": "",
        "mock_synthesis_latency_trials_ms": "",
        "mean_mock_synthesis_latency_ms": "",
        "sd_mock_synthesis_latency_ms": "",
        "local_pipeline_latency_trials_ms": "",
        "mean_local_pipeline_latency_ms": "",
        "sd_local_pipeline_latency_ms": "",
    }
    if local_advisory is not None:
        row.update(
            {
                "current_advisory_state": local_advisory["advisory_state"],
                "current_evidence_status": local_advisory["evidence_status"],
                "current_evidence_grounded": local_advisory["evidence_grounded"],
                "mock_synthesis_latency_trials_ms": json.dumps(
                    local_advisory["mock_synthesis_trials_ms"]
                ),
                "mean_mock_synthesis_latency_ms": local_advisory[
                    "mock_synthesis_latency_ms"
                ]["mean_ms"],
                "sd_mock_synthesis_latency_ms": local_advisory[
                    "mock_synthesis_latency_ms"
                ]["sample_standard_deviation_ms"],
                "local_pipeline_latency_trials_ms": json.dumps(
                    local_advisory["pipeline_trials_ms"]
                ),
                "mean_local_pipeline_latency_ms": local_advisory[
                    "pipeline_latency_ms"
                ]["mean_ms"],
                "sd_local_pipeline_latency_ms": local_advisory[
                    "pipeline_latency_ms"
                ]["sample_standard_deviation_ms"],
            }
        )
    return row


def _write_results_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8-sig",
        dir=path.parent,
        prefix=path.stem + "_",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, path)


def _pool_metrics(
    benchmark: List[Dict[str, Any]],
    configuration_rows: List[Dict[str, Any]],
    pool: Dict[Tuple[str, str], Dict[str, Any]],
    query_status: Dict[str, Dict[str, Any]],
    labels: Dict[str, Dict[str, int]],
) -> Dict[str, Any]:
    query_metrics = []
    known_hits = 0
    labeled_hits = 0
    returned_passages = 0
    empty_queries = 0
    latency_values = [
        latency
        for row in configuration_rows
        for latency in row["latencies_ms"]
    ]
    for row in configuration_rows:
        query_id = row["query_id"]
        retrieved = row["retrieved_ids"]
        returned_passages += len(retrieved)
        if not retrieved:
            empty_queries += 1
        query_labels = labels.get(query_id, {})
        labeled_hits += sum(chunk_id in query_labels for chunk_id in retrieved)
        known_hits += sum(
            query_labels.get(chunk_id, 0) > 0 for chunk_id in retrieved
        )
        if query_status[query_id]["complete"]:
            pool_ids = {
                chunk_id
                for candidate_query_id, chunk_id in pool
                if candidate_query_id == query_id
            }
            pool_labels = {
                chunk_id: query_labels[chunk_id]
                for chunk_id in pool_ids
                if chunk_id in query_labels
            }
            metrics = calculate_query_metrics(retrieved, pool_labels)
            if metrics is not None:
                query_metrics.append(metrics)

    benchmark_ids = {query["query_id"] for query in benchmark}
    complete_query_count = sum(
        query_status[query_id]["complete"] for query_id in benchmark_ids
    )
    metrics_ready = complete_query_count == len(benchmark)
    return {
        "query_count": len(benchmark),
        "returned_passage_count_top5": returned_passages,
        "empty_result_query_count": empty_queries,
        "empty_result_rate": round(empty_queries / len(benchmark), 4),
        "latency_ms": _timing_summary(latency_values),
        "complete_pooled_judgment_query_count": complete_query_count,
        "retrieved_passages_with_final_human_labels": labeled_hits,
        "known_human_relevant_hits_partial_only": known_hits,
        "relevant_passages_retrieved": (
            sum(
                sum(
                    chunk_id in query_status[row["query_id"]]["relevant_ids"]
                    for chunk_id in row["retrieved_ids"]
                )
                for row in configuration_rows
            )
            if metrics_ready
            else None
        ),
        "metrics_status": (
            "measured_on_complete_pooled_judgments"
            if metrics_ready
            else "awaiting_human_annotation"
        ),
        "final_metrics": _macro_metrics(query_metrics) if metrics_ready else None,
        "metric_query_count": len(query_metrics) if metrics_ready else 0,
    }


def _runtime_environment() -> Dict[str, Any]:
    try:
        device = str(embedding_service.model.device)
    except (AttributeError, OSError, RuntimeError, ValueError):
        device = "unknown"
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    except ImportError:
        cuda_available = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "cuda_available": cuda_available,
        "embedding_device": device,
    }


def _git_state() -> Dict[str, Any]:
    import subprocess

    def run_git(*args: str) -> Optional[str]:
        try:
            return subprocess.check_output(
                ["git", *args],
                cwd=ROOT_DIR,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    dirty = run_git("status", "--porcelain")
    return {
        "branch": run_git("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": run_git("rev-parse", "HEAD"),
        "worktree_dirty": bool(dirty),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


async def run_evaluation(
    benchmark_path: Path,
    reviews_path: Path,
    annotation_path: Path,
    trials: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    benchmark_data = json.loads(benchmark_path.read_text(encoding="utf-8-sig"))
    benchmark = benchmark_data.get("queries", [])
    if not benchmark:
        raise ValueError(f"No queries found in benchmark {benchmark_path}.")
    counts_by_crop = Counter(query["crop"] for query in benchmark)
    if set(counts_by_crop) != set(settings.supported_crops):
        raise ValueError(
            "Benchmark must cover exactly the configured five supported crops."
        )
    if any(count != counts_by_crop[settings.supported_crops[0]] for count in counts_by_crop.values()):
        raise ValueError("Benchmark is not balanced across supported crops.")
    if settings.llm_provider.lower() != "mock":
        raise RuntimeError(
            "This evaluator only measures the deterministic mock path and refuses "
            "to send prompts to a configured external LLM."
        )

    live_chunks = vector_store.all_chunks()
    benchmark_by_id = {query["query_id"]: query for query in benchmark}
    existing_labels, existing_label_stats = _load_existing_final_labels(
        reviews_path, benchmark_by_id, live_chunks
    )

    retrieval_service.embedding.embed_query(benchmark[0]["query"])
    for configuration in CONFIGURATIONS:
        _retrieve(benchmark[0], configuration)

    rankings: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for query in benchmark:
        for configuration in CONFIGURATIONS:
            latencies_ms = []
            trial_chunks = []
            for _ in range(trials):
                started = time.perf_counter()
                chunks = _retrieve(query, configuration)
                latencies_ms.append((time.perf_counter() - started) * 1000)
                trial_chunks.append(chunks)
            first_ids = [
                chunk.chunk_id for chunk in trial_chunks[0] if chunk.chunk_id
            ]
            trial_ids = [
                [chunk.chunk_id for chunk in chunks if chunk.chunk_id]
                for chunks in trial_chunks
            ]
            rankings[(query["query_id"], configuration)] = {
                "query_id": query["query_id"],
                "configuration": configuration,
                "retrieved_ids": first_ids,
                "latencies_ms": [round(value, 3) for value in latencies_ms],
                "latency_mean_ms": _mean(latencies_ms),
                "latency_sd_ms": _sd(latencies_ms),
                "stable": all(ids == first_ids for ids in trial_ids),
                "trial_chunks": trial_chunks,
            }

    pool = _candidate_pool(
        benchmark, rankings, existing_labels, live_chunks
    )
    annotation_rows = _write_annotation_sheet(
        annotation_path, pool, existing_labels
    )
    labels = _final_labels_by_query(annotation_rows)
    query_status = _query_pool_status(benchmark, pool, labels)

    local_trials: Dict[str, List[Dict[str, Any]]] = {}
    for query in benchmark:
        local_trials[query["query_id"]] = [
            await _run_local_advisory_trial(query)
            for _ in range(trials)
        ]

    metric_rows = []
    for query in benchmark:
        query_id = query["query_id"]
        local = local_trials[query_id]
        local_summary = {
            "advisory_state": local[0]["advisory_state"],
            "evidence_status": local[0]["evidence_status"],
            "evidence_grounded": local[0]["evidence_grounded"],
            "mock_synthesis_trials_ms": [
                round(row["mock_synthesis_ms"], 3) for row in local
            ],
            "mock_synthesis_latency_ms": _timing_summary(
                row["mock_synthesis_ms"] for row in local
            ),
            "pipeline_trials_ms": [
                round(row["local_pipeline_ms"], 3) for row in local
            ],
            "pipeline_latency_ms": _timing_summary(
                row["local_pipeline_ms"] for row in local
            ),
        }
        for configuration in CONFIGURATIONS:
            ranking = rankings[(query_id, configuration)]
            metric_row = _query_metrics_row(
                query=query,
                configuration=configuration,
                ranking=ranking,
                pool_status=query_status[query_id],
                labels=labels,
                local_advisory=(
                    local_summary if configuration == "D_current_hybrid_RRF" else None
                ),
            )
            metric_rows.append(metric_row)

    configuration_summaries = {}
    for configuration in CONFIGURATIONS:
        config_rows = [
            rankings[(query["query_id"], configuration)]
            for query in benchmark
        ]
        config_summary = _pool_metrics(
            benchmark, config_rows, pool, query_status, labels
        )
        config_summary["controls"] = CONFIGURATIONS[configuration]
        config_summary["ranking_stable_query_count"] = sum(
            row["stable"] for row in config_rows
        )
        config_summary["per_crop"] = {}
        for crop in settings.supported_crops:
            crop_queries = [query for query in benchmark if query["crop"] == crop]
            crop_rows = [
                rankings[(query["query_id"], configuration)]
                for query in crop_queries
            ]
            crop_summary = _pool_metrics(
                crop_queries, crop_rows, pool, query_status, labels
            )
            crop_summary["candidate_query_document_pairs"] = sum(
                key[0] in {query["query_id"] for query in crop_queries}
                for key in pool
            )
            crop_summary["human_final_labels_in_pool"] = sum(
                query_status[query["query_id"]]["judged_pool_pairs"]
                for query in crop_queries
            )
            crop_summary["unjudged_pool_pairs"] = sum(
                query_status[query["query_id"]]["unjudged_pool_pairs"]
                for query in crop_queries
            )
            config_summary["per_crop"][crop] = crop_summary
        configuration_summaries[configuration] = config_summary

    pool_size = len(pool)
    judged_pool_pairs = sum(
        row["final_relevance_label"] in {"0", "1", "2"}
        for row in annotation_rows
        if (row.get("query_id", ""), row.get("chunk_id", "")) in pool
    )
    complete_query_count = sum(
        row["complete"] for row in query_status.values()
    )
    hybrid_local_trials = [
        row
        for query in benchmark
        for row in local_trials[query["query_id"]]
    ]
    per_crop_advisory = {}
    for crop in settings.supported_crops:
        crop_queries = [query for query in benchmark if query["crop"] == crop]
        crop_trials = [
            trial
            for query in crop_queries
            for trial in local_trials[query["query_id"]]
        ]
        first_trials = [local_trials[query["query_id"]][0] for query in crop_queries]
        per_crop_advisory[crop] = {
            "query_count": len(crop_queries),
            "mean_mock_synthesis_latency_ms": _timing_summary(
                row["mock_synthesis_ms"] for row in crop_trials
            ),
            "mean_local_pipeline_latency_ms": _timing_summary(
                row["local_pipeline_ms"] for row in crop_trials
            ),
            "no_safe_recommendation_count": sum(
                row["advisory_state"] == "no_safe_recommendation"
                for row in first_trials
            ),
            "no_safe_recommendation_rate": round(
                sum(row["advisory_state"] == "no_safe_recommendation" for row in first_trials)
                / len(first_trials),
                4,
            ),
            "limited_evidence_count": sum(
                row["advisory_state"] == "limited_evidence_precaution"
                for row in first_trials
            ),
            "evidence_grounded_count": sum(
                row["evidence_grounded"] for row in first_trials
            ),
        }

    query_intent_counts = Counter(query.get("intent", "unspecified") for query in benchmark)
    benchmark_sha = _sha256(benchmark_path)
    ids_hash = hashlib.sha256(
        "\n".join(sorted(chunk.chunk_id or "" for chunk in live_chunks)).encode("utf-8")
    ).hexdigest()
    runtime = _runtime_environment()
    git_state = _git_state()
    llm_key_presence = {
        "groq_key_present": bool(settings.groq_api_key),
        "openai_key_present": bool(settings.openai_api_key),
        "gemini_key_present": bool(settings.gemini_api_key),
    }

    cottonbot = {
        "source": (
            "Numeric values transcribed from the user-provided Table 3, Table 4, "
            "and irrigation extracts; publisher full text and evaluation methods "
            "could not be accessed for independent verification."
        ),
        "article_doi": "10.1016/j.atech.2025.101640",
        "table_3_example_row": {
            "embedding": "all-MiniLM-L6-v2",
            "vector_store": "FAISS",
            "mrr": 0.8855,
            "recall_at_5": 0.9476,
            "precision_at_5": 0.9285,
        },
        "table_4_llama_3_1_8b": {
            "faithfulness": 0.9681,
            "cosine_similarity": 0.9523,
            "average_generation_time_seconds": 6.2,
        },
        "irrigation_values": {
            "hybrid_lstm_r2_up_to": 0.98,
            "one_day_ahead_mae_below": 1.0,
            "manual_estimate_mae": 1.4,
            "one_day_decision_agreement_percent": 100,
            "cotton_threshold_kpa": 45,
            "example_root_zone_tension_kpa": 52.3,
            "example_irrigation_inches": 0.75,
            "example_recommendation_within_hours": 24,
        },
        "methodology_status": (
            "Exact metric formulas, judgment protocol, query set, reference "
            "answers, repetitions, hardware, irrigation split, and test sample "
            "sizes were not independently accessible; exact reproduction is not "
            "claimed."
        ),
    }
    comparison = [
        {
            "metric": "MRR",
            "cottonbot_published_result": 0.8855,
            "cottonbot_context": "Supplied Table 3 row: FAISS + all-MiniLM-L6-v2.",
            "agriintel_measured_result": None,
            "status": "Awaiting complete human pooled judgments; AgriIntel protocol reports MRR@5.",
        },
        {
            "metric": "Recall@5",
            "cottonbot_published_result": 0.9476,
            "cottonbot_context": "Supplied Table 3 row: FAISS + all-MiniLM-L6-v2.",
            "agriintel_measured_result": None,
            "status": "Awaiting complete human pooled judgments.",
        },
        {
            "metric": "Precision@5",
            "cottonbot_published_result": 0.9285,
            "cottonbot_context": "Supplied Table 3 row: FAISS + all-MiniLM-L6-v2.",
            "agriintel_measured_result": None,
            "status": "Awaiting complete human pooled judgments.",
        },
        {
            "metric": "Faithfulness",
            "cottonbot_published_result": 0.9681,
            "cottonbot_context": "Supplied Table 4: Llama 3.1 8B.",
            "agriintel_measured_result": None,
            "status": "Not measured; mock path is not a generative LLM and no validated reference set exists.",
        },
        {
            "metric": "Cosine similarity",
            "cottonbot_published_result": 0.9523,
            "cottonbot_context": "Supplied Table 4: Llama 3.1 8B.",
            "agriintel_measured_result": None,
            "status": "Not measured; no validated human reference answers.",
        },
        {
            "metric": "Generation latency",
            "cottonbot_published_result": "6.2 s",
            "cottonbot_context": "Supplied Table 4: Llama 3.1 8B.",
            "agriintel_measured_result": None,
            "status": "No real LLM provider active; deterministic synthesis timings are reported separately and are not comparable.",
        },
        {
            "metric": "Retrieval latency",
            "cottonbot_published_result": None,
            "cottonbot_context": "Not available in the supplied CottonBot metric tables.",
            "agriintel_measured_result": configuration_summaries[
                "D_current_hybrid_RRF"
            ]["latency_ms"]["mean_ms"],
            "status": "Measured as local retrieval latency; no like-for-like CottonBot value.",
        },
        {
            "metric": "Irrigation prediction performance",
            "cottonbot_published_result": {
                "hybrid_lstm_r2_up_to": 0.98,
                "one_day_mae_below_vs_manual": [1.0, 1.4],
                "decision_agreement_percent": 100,
            },
            "cottonbot_context": "Values supplied in the task brief; exact experimental context not independently accessible.",
            "agriintel_measured_result": None,
            "status": "Not implemented: no soil-moisture sensor, LSTM forecast, or sensor-based decision test.",
        },
    ]

    metrics = {
        "evaluation_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "repository": git_state,
        "runtime_environment": runtime,
        "effective_model_configuration": {
            "llm_provider": settings.llm_provider,
            "llm_generation_is_real": False,
            "groq_model_setting": settings.groq_model,
            "provider_key_presence_only": llm_key_presence,
            "embedding_model": settings.embedding_model_name,
            "embedding_device": runtime["embedding_device"],
            "vector_database": "ChromaDB",
            "collection_name": settings.chroma_collection_name,
            "reranker_enabled": settings.reranker_enabled,
            "retrieval_mode": settings.retrieval_mode,
            "default_api_top_k": settings.default_top_k,
        },
        "dataset": {
            "benchmark_path": str(benchmark_path.relative_to(ROOT_DIR)),
            "benchmark_sha256": benchmark_sha,
            "query_count": len(benchmark),
            "queries_by_crop": dict(counts_by_crop),
            "queries_by_intent": dict(query_intent_counts),
            "live_chroma_vector_count": len(live_chunks),
            "live_chroma_chunk_id_sha256": ids_hash,
            "unsupported_crop_queries_included_in_retrieval_metrics": False,
        },
        "protocol": {
            "retrieval_top_k": TOP_K,
            "latency_trial_count_per_query_configuration": trials,
            "retrieval_warmup": "One unmeasured invocation of each configuration; model/index initialization excluded.",
            "relevance_labels": {
                "0": "not relevant",
                "1": "partially relevant",
                "2": "highly relevant",
                "binary_relevant": "Labels 1 and 2 count as relevant.",
                "source": "Human final/adjudicated labels only; existing final labels reused only after exact query/crop/passage-to-live-chunk match.",
                "heuristic_or_model_labels_used": False,
            },
            "candidate_pool": (
                "Union of top-5 results across five retrieval configurations and all timing trials, "
                "plus previously finalized exact-matching human-reviewed chunks."
            ),
            "mrr": "MRR@5: reciprocal rank of first relevant chunk within top 5.",
            "precision_at_5": "Relevant unique returned chunks in top 5 divided by 5.",
            "recall_at_5": "Relevant unique returned chunks in top 5 divided by all judged relevant chunks in the pooled query set.",
            "aggregation": "Macro-average over queries with at least one judged relevant pooled chunk; final overall metrics require all 50 pooled query candidate sets to be fully adjudicated.",
            "latency": "Mean and sample standard deviation over repeated trials, in milliseconds.",
            "cottonbot_methodology": cottonbot["methodology_status"],
        },
        "annotation_progress": {
            "annotation_sheet_path": str(annotation_path.relative_to(ROOT_DIR)),
            "candidate_query_document_pairs": pool_size,
            "final_human_labeled_pairs_in_candidate_pool": judged_pool_pairs,
            "remaining_unjudged_candidate_pairs": pool_size - judged_pool_pairs,
            "query_pools_complete": complete_query_count,
            "query_pools_incomplete": len(benchmark) - complete_query_count,
            "previous_human_review": existing_label_stats,
            "existing_heuristic_labels_reused": False,
            "note": (
                "The source human-review CSV is preserved. Its 19 finalized labels were "
                "mapped by exact normalized passage text and query/crop to unique live chunk IDs; "
                "other fields such as suggested_label were not used."
            ),
        },
        "retrieval": {
            "configurations": configuration_summaries,
        },
        "current_mock_advisory": {
            "provider": settings.llm_provider,
            "real_llm_generation": False,
            "faithfulness": None,
            "cosine_similarity": None,
            "llm_generation_latency_ms": None,
            "latency_trials_per_query": trials,
            "deterministic_synthesis_latency_ms": _timing_summary(
                row["mock_synthesis_ms"] for row in hybrid_local_trials
            ),
            "local_pipeline_latency_ms": _timing_summary(
                row["local_pipeline_ms"] for row in hybrid_local_trials
            ),
            "local_pipeline_definition": (
                "Query understanding + current hybrid top-4 retrieval + offline deterministic "
                "synthesis + evidence coverage; no location/weather network request, HTTP transport, "
                "or SQLite persistence."
            ),
            "per_crop": per_crop_advisory,
            "faithfulness_cosine_blocker": (
                "No human-validated reference answers and no active real LLM provider."
            ),
        },
        "unsupported_crop_safety": {
            "included_in_retrieval_metrics": False,
            "expected_behavior": "Recognized crops outside the five-crop list are rejected before retrieval.",
            "regression_coverage": "Existing advisory tests cover tomato and potato names; run result is reported separately from this benchmark.",
        },
        "irrigation": {
            "weather_context_implemented": True,
            "irrigation_retrieval_can_be_annotated": True,
            "soil_moisture_sensors_implemented": False,
            "lstm_soil_moisture_forecasting_implemented": False,
            "sensor_based_irrigation_decision_test_implemented": False,
            "prediction_metrics": None,
            "reason": "AgriIntel has no sensor inputs or soil-moisture prediction model; no prediction accuracy is reported.",
        },
        "cottonbot": cottonbot,
        "comparison_table": comparison,
        "files": {
            "query_results_csv": str(
                (settings.evaluation_dir / "agriintel_query_results.csv").relative_to(ROOT_DIR)
            ),
            "metrics_json": str(
                (settings.evaluation_dir / "agriintel_final_metrics.json").relative_to(ROOT_DIR)
            ),
        },
        "limitations": [
            "AgriIntel MRR@5, Recall@5, and Precision@5 are not final until the pooled annotation sheet is completely human-judged.",
            "Only existing final human labels were reused; heuristic labels and suggested labels were excluded.",
            "The CottonBot paper's full methodology and source tables could not be independently accessed; supplied values are not represented as independently verified.",
            "No real generation model was active; deterministic synthesis latency is not comparable to an LLM benchmark.",
            "Faithfulness and cosine similarity need human-validated reference answers.",
            "The measured local advisory pipeline excludes HTTP transport, weather network calls, and persistent logging.",
            "No soil-moisture sensors, LSTM irrigation predictor, or irrigation decision-accuracy study are implemented.",
        ],
    }

    return metrics, metric_rows


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=settings.evaluation_dir / "retrieval_benchmark.json",
    )
    parser.add_argument(
        "--human-reviews",
        type=Path,
        default=settings.evaluation_dir
        / "pilot_results"
        / "pilot_annotation_human_review.csv",
    )
    parser.add_argument(
        "--annotation-sheet",
        type=Path,
        default=settings.evaluation_dir / "agriintel_annotation_sheet.csv",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help="Timed retrieval and deterministic advisory trials per query.",
    )
    parser.add_argument(
        "--overwrite-results",
        action="store_true",
        help="Explicitly replace generated metrics JSON and query-results CSV.",
    )
    args = parser.parse_args(argv)
    if args.trials < 2:
        parser.error("--trials must be at least 2 to report a sample standard deviation.")

    metrics_path = settings.evaluation_dir / "agriintel_final_metrics.json"
    query_results_path = settings.evaluation_dir / "agriintel_query_results.csv"
    if not args.overwrite_results and (
        metrics_path.exists() or query_results_path.exists()
    ):
        raise FileExistsError(
            "Generated result files already exist. Preserve them or rerun with "
            "--overwrite-results after reviewing the diff."
        )

    metrics, query_rows = asyncio.run(
        run_evaluation(
            benchmark_path=args.benchmark.resolve(),
            reviews_path=args.human_reviews.resolve(),
            annotation_path=args.annotation_sheet.resolve(),
            trials=args.trials,
        )
    )
    _write_results_csv(query_results_path, query_rows)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=metrics_path.parent,
        prefix=metrics_path.stem + "_",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary_metrics_path = Path(handle.name)
        handle.write(
            json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    os.replace(temporary_metrics_path, metrics_path)
    print(
        json.dumps(
            {
                "query_count": metrics["dataset"]["query_count"],
                "candidate_pairs": metrics["annotation_progress"][
                    "candidate_query_document_pairs"
                ],
                "human_labeled_pairs": metrics["annotation_progress"][
                    "final_human_labeled_pairs_in_candidate_pool"
                ],
                "remaining_human_labels": metrics["annotation_progress"][
                    "remaining_unjudged_candidate_pairs"
                ],
                "overall_retrieval_metrics_status": {
                    name: summary["metrics_status"]
                    for name, summary in metrics["retrieval"][
                        "configurations"
                    ].items()
                },
                "outputs": {
                    "metrics": str(metrics_path.resolve()),
                    "query_results": str(query_results_path.resolve()),
                    "annotation_sheet": str(args.annotation_sheet.resolve()),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
