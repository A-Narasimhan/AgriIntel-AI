"""Reproducible retrieval comparison for the manually annotated benchmark."""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.config import settings
from app.services.retrieval_service import retrieval_service


CONFIGURATIONS = {
    "A_baseline": {
        "mode": "baseline",
        "crop": False,
        "intent": False,
        "stage": False,
        "hybrid": False,
        "rerank": False,
    },
    "B_crop_aware": {
        "mode": "enhanced",
        "crop": True,
        "intent": False,
        "stage": False,
        "hybrid": False,
        "rerank": False,
    },
    "C_crop_intent_stage": {
        "mode": "enhanced",
        "crop": True,
        "intent": True,
        "stage": True,
        "hybrid": False,
        "rerank": False,
    },
    "D_full_proposed": {
        "mode": "enhanced",
        "crop": True,
        "intent": True,
        "stage": True,
        "hybrid": True,
        "rerank": True,
    },
    "E_lexical_only": {
        "mode": "lexical",
        "crop": False,
        "intent": False,
        "stage": False,
        "hybrid": False,
        "rerank": False,
    },
}


def _relevant_ids(item: Dict[str, Any]) -> Set[str]:
    """Return binary relevance only for adjudicated human labels."""
    if not _is_adjudicated(item):
        return set()
    ids = set(item.get("relevant_chunk_ids") or [])
    labels = item.get("relevance_labels") or {}
    valid = set()
    for chunk_id in ids:
        label = labels.get(chunk_id)
        if isinstance(label, int) and label in (0, 1, 2):
            if label > 0:
                valid.add(chunk_id)
    return valid


def _is_adjudicated(item: Dict[str, Any]) -> bool:
    """Reject blank, heuristic and unresolved conflicting annotations."""
    if item.get("adjudicated") is not True:
        return False
    if item.get("human_adjudicated") is not True:
        return False
    if item.get("label_conflict") is True or item.get("unresolved") is True:
        return False
    labels = item.get("relevance_labels") or {}
    if not isinstance(labels, dict) or not labels:
        return False
    ids = item.get("relevant_chunk_ids")
    if not isinstance(ids, list) or not ids:
        return False
    if any(label not in (0, 1, 2) for label in labels.values()):
        return False
    return all(chunk_id in labels for chunk_id in ids)


def calculate_ndcg(retrieved_ids: List[str], relevance_labels: Dict[str, int], top_k: int = 5) -> Optional[float]:
    """Calculate nDCG@K from an adjudicated graded relevance map."""
    if not relevance_labels:
        return None
    if any(label not in (0, 1, 2) for label in relevance_labels.values()):
        return None
    dcg = sum(
        (2 ** relevance_labels.get(chunk_id, 0) - 1) / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved_ids[:top_k], start=1)
    )
    ideal_labels = sorted(relevance_labels.values(), reverse=True)[:top_k]
    idcg = sum(
        (2 ** label - 1) / math.log2(rank + 1)
        for rank, label in enumerate(ideal_labels, start=1)
    )
    return dcg / idcg if idcg else 0.0


def calculate_metrics(retrieved_ids: List[str], relevant_ids: Set[str], top_k: int = 5) -> Optional[Dict[str, float]]:
    """Calculate retrieval metrics only when verified labels are available."""
    if not relevant_ids:
        return None
    top_ids = retrieved_ids[:top_k]
    relevant_top = [chunk_id for chunk_id in top_ids if chunk_id in relevant_ids]
    first_rank = next(
        (rank for rank, chunk_id in enumerate(top_ids, start=1) if chunk_id in relevant_ids),
        None,
    )
    return {
        "precision_at_5": len(relevant_top) / top_k,
        "recall_at_5": len(relevant_top) / len(relevant_ids),
        "mrr": 1.0 / first_rank if first_rank else 0.0,
        "hit_rate_at_5": 1.0 if relevant_top else 0.0,
    }


def _query_configuration(item: Dict[str, Any], name: str, rerank_enabled: bool) -> Dict[str, Any]:
    config = CONFIGURATIONS[name]
    rerank_requested = config["rerank"] and rerank_enabled
    start = time.perf_counter()
    if config["mode"] == "lexical":
        chunks = retrieval_service._lexical_search(
            query=item["query"],
            crop=None,
            top_k=5,
        )
    else:
        chunks = retrieval_service.retrieve(
            query=item["query"],
            crop=item["crop"] if config["crop"] else None,
            top_k=5,
            intent=item["intent"] if config["intent"] else None,
            growth_stage=item.get("growth_stage") if config["stage"] else None,
            mode=config["mode"],
            rerank=rerank_requested,
            hybrid=config["hybrid"],
        )
    latency_ms = (time.perf_counter() - start) * 1000
    retrieved_ids = [chunk.chunk_id for chunk in chunks if chunk.chunk_id]
    metrics = calculate_metrics(retrieved_ids, _relevant_ids(item))
    if metrics is not None:
        ndcg = calculate_ndcg(
            retrieved_ids,
            item.get("relevance_labels") or {},
            top_k=5,
        )
        if ndcg is not None:
            metrics["ndcg_at_5"] = ndcg
    reranker_status = (
        retrieval_service.reranker_status
        if rerank_requested
        else "disabled_by_cli"
        if config["rerank"]
        else "not_requested"
    )
    reranker_fallback = rerank_requested and reranker_status in {"unavailable", "failed"}
    return {
        "query_id": item["query_id"],
        "configuration": name,
        "crop": item["crop"],
        "intent": item.get("intent"),
        "growth_stage": item.get("growth_stage"),
        "query": item["query"],
        "retrieved_chunk_ids": retrieved_ids,
        "retrieved_chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source": chunk.source,
                "page": chunk.page,
                "crop": chunk.crop,
                "score": chunk.score,
                "distance": chunk.distance,
                "rerank_score": chunk.rerank_score,
            }
            for chunk in chunks
        ],
        "latency_ms": round(latency_ms, 3),
        "insufficient_evidence": len(chunks) == 0,
        "metrics": metrics,
        "retrieval_controls": {
            "crop_filter": config["crop"],
            "intent_filter": config["intent"],
            "growth_stage_ranking": config["stage"],
            "hybrid_rrf": config["hybrid"],
        },
        "reranker_requested": rerank_requested,
        "reranker_status": reranker_status,
        "reranker_fallback": reranker_fallback,
    }


def evaluate(benchmark_path: Path, rerank_enabled: bool) -> Dict[str, Any]:
    with benchmark_path.open("r", encoding="utf-8") as handle:
        benchmark = json.load(handle)
    queries = benchmark.get("queries", [])
    details = [
        _query_configuration(item, configuration, rerank_enabled)
        for item in queries
        for configuration in CONFIGURATIONS
    ]
    labeled = [row for row in details if row["metrics"] is not None]
    summary: Dict[str, Any] = {
        "benchmark": str(benchmark_path),
        "annotation_status": benchmark.get("annotation_status", "unknown"),
        "query_count": len(queries),
        "configuration_count": len(CONFIGURATIONS),
        "metrics_status": "measured" if labeled else "awaiting_human_annotation",
        "configurations": {},
        "details": details,
    }
    for configuration in CONFIGURATIONS:
        config = CONFIGURATIONS[configuration]
        rows = [row for row in labeled if row["configuration"] == configuration]
        summary["configurations"][configuration] = {
            "query_count": len(queries),
            "retrieval_controls": {
                "crop_filter": config["crop"],
                "intent_filter": config["intent"],
                "growth_stage_ranking": config["stage"],
                "hybrid_rrf": config["hybrid"],
                "reranking": config["rerank"],
            },
            "labeled_query_count": len(rows),
            "insufficient_evidence_count": sum(
                row["insufficient_evidence"] for row in details if row["configuration"] == configuration
            ),
            "latency_ms_mean": _mean(
                row["latency_ms"] for row in details if row["configuration"] == configuration
            ),
            "metrics": {
                metric: _mean(row["metrics"][metric] for row in rows)
                for metric in ("precision_at_5", "recall_at_5", "mrr", "ndcg_at_5", "hit_rate_at_5")
                if any(metric in row["metrics"] for row in rows)
            } if rows else None,
        }
    return summary


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return round(sum(values) / len(values), 6) if values else 0.0


def write_outputs(result: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retrieval_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    with (output_dir / "retrieval_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "query_id", "configuration", "crop", "latency_ms",
                "insufficient_evidence", "retrieved_chunk_ids", "metrics_status",
                "crop_filter", "intent_filter", "growth_stage_ranking",
                "hybrid_rrf", "reranker_requested", "reranker_status",
                "reranker_fallback",
            ],
        )
        writer.writeheader()
        for row in result["details"]:
            writer.writerow({
                "query_id": row["query_id"],
                "configuration": row["configuration"],
                "crop": row["crop"],
                "latency_ms": row["latency_ms"],
                "insufficient_evidence": row["insufficient_evidence"],
                "retrieved_chunk_ids": json.dumps(row["retrieved_chunk_ids"]),
                "metrics_status": "measured" if row["metrics"] else "awaiting_human_annotation",
                **row["retrieval_controls"],
                "reranker_requested": row["reranker_requested"],
                "reranker_status": row["reranker_status"],
                "reranker_fallback": row["reranker_fallback"],
            })


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=settings.evaluation_dir / "retrieval_benchmark.json",
    )
    parser.add_argument(
        "--disable-reranker",
        action="store_true",
        help="Skip cross-encoder loading for configuration D.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.evaluation_dir / "configured_results",
        help="Directory for new results; existing evaluation outputs are not overwritten.",
    )
    args = parser.parse_args(argv)
    result = evaluate(args.benchmark, not args.disable_reranker)
    write_outputs(result, args.output_dir)
    print(json.dumps({
        "query_count": result["query_count"],
        "metrics_status": result["metrics_status"],
        "output_dir": str(args.output_dir.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
