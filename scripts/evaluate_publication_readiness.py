"""Evaluation-only runner for AgriIntel AI retrieval and safety experiments."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.query_service import query_service
from app.services.retrieval_service import retrieval_service
from app.services.llm_service import llm_service
from scripts.evaluate_retrieval import (
    calculate_metrics,
    calculate_ndcg,
)


VALID_MODES = ("semantic_only", "lexical_only", "hybrid_rrf", "current")


def is_adjudicated_label(item: Dict[str, Any]) -> bool:
    """Return true only for complete, non-conflicting human adjudication."""
    if item.get("adjudicated") is not True:
        return False
    if item.get("human_adjudicated") is not True:
        return False
    if item.get("label_conflict") is True or item.get("unresolved") is True:
        return False
    if item.get("annotation_status") not in (None, "adjudicated"):
        return False
    labels = item.get("relevance_labels")
    ids = item.get("relevant_chunk_ids")
    if not isinstance(labels, dict) or not labels:
        return False
    if not isinstance(ids, list) or not ids:
        return False
    if any(label not in (0, 1, 2) for label in labels.values()):
        return False
    if any(chunk_id not in labels for chunk_id in ids):
        return False
    return True


def relevant_ids(item: Dict[str, Any]) -> set[str]:
    if not is_adjudicated_label(item):
        return set()
    labels = item.get("relevance_labels") or {}
    return {
        chunk_id
        for chunk_id in item.get("relevant_chunk_ids", [])
        if isinstance(labels.get(chunk_id), int) and labels[chunk_id] > 0
    }


def snapshot_hash() -> Dict[str, Any]:
    """Hash the exact currently loaded Chroma corpus without modifying it."""
    collection = retrieval_service.vector_store._collection
    rows = collection.get(include=["documents", "metadatas"])
    ids = rows.get("ids") or []
    documents = rows.get("documents") or []
    metadatas = rows.get("metadatas") or []
    corpus_rows = sorted(
        zip(
            ids,
            documents,
            metadatas,
        ),
        key=lambda row: row[0],
    )
    ordered = [
        {
            "chunk_id": chunk_id,
            "text": text,
            "metadata": metadata,
        }
        for chunk_id, text, metadata in corpus_rows
    ]
    encoded = json.dumps(
        ordered,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "collection": retrieval_service.vector_store.collection_name,
        "vector_count": collection.count(),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def retrieve_mode(mode: str, item: Dict[str, Any]) -> List[Any]:
    query = item["query"]
    crop = item["crop"]
    intent = item.get("intent")
    stage = item.get("growth_stage")
    if mode == "semantic_only":
        return retrieval_service.retrieve(
            query=query,
            crop=crop,
            top_k=5,
            intent=None,
            intents=None,
            growth_stage=None,
            location=None,
            mode="baseline",
            rerank=False,
            hybrid=False,
        )
    if mode == "lexical_only":
        return retrieval_service._lexical_search(
            query=query,
            crop=crop,
            top_k=5,
        )
    if mode == "hybrid_rrf":
        return retrieval_service.retrieve(
            query=query,
            crop=crop,
            top_k=5,
            intent=intent,
            intents=[intent] if intent else None,
            growth_stage=stage,
            location=None,
            mode="enhanced",
            rerank=False,
            hybrid=True,
        )
    if mode == "current":
        return retrieval_service.retrieve(
            query=query,
            crop=crop,
            top_k=5,
            intent=intent,
            intents=[intent] if intent else None,
            growth_stage=stage,
            location=None,
            mode="enhanced",
            rerank=None,
            hybrid=None,
        )
    raise ValueError(f"Unknown evaluation mode: {mode}")


def evaluate_retrieval(benchmark_path: Path) -> Dict[str, Any]:
    with benchmark_path.open("r", encoding="utf-8") as handle:
        benchmark = json.load(handle)
    queries = benchmark.get("queries", [])
    snapshot = snapshot_hash()
    output: Dict[str, Any] = {
        "benchmark": str(benchmark_path),
        "annotation_status": benchmark.get("annotation_status", "unknown"),
        "snapshot": snapshot,
        "query_count": len(queries),
        "adjudicated_query_count": sum(
            1 for item in queries if is_adjudicated_label(item)
        ),
        "excluded_label_count": sum(
            1 for item in queries if not is_adjudicated_label(item)
        ),
        "modes": {},
    }

    for mode in VALID_MODES:
        rows = []
        for item in queries:
            chunks = retrieve_mode(mode, item)
            retrieved_ids = [
                chunk.chunk_id
                for chunk in chunks
                if chunk.chunk_id
            ]
            valid_relevance = is_adjudicated_label(item)
            labels = item.get("relevance_labels") or {}
            rel_ids = relevant_ids(item)
            metrics = calculate_metrics(
                retrieved_ids,
                rel_ids,
                top_k=5,
            ) if valid_relevance else None
            if metrics is not None:
                ndcg = calculate_ndcg(retrieved_ids, labels, top_k=5)
                if ndcg is not None:
                    metrics["ndcg_at_5"] = ndcg
            rows.append({
                "query_id": item["query_id"],
                "retrieved_chunk_ids": retrieved_ids,
                "metrics": metrics,
                "label_status": "adjudicated" if valid_relevance else "excluded",
            })

        metric_names = ("precision_at_5", "recall_at_5", "mrr", "ndcg_at_5")
        measured = [row["metrics"] for row in rows if row["metrics"] is not None]
        output["modes"][mode] = {
            "measured_query_count": len(measured),
            "metrics": {
                name: round(
                    sum(row[name] for row in measured) / len(measured),
                    6,
                )
                for name in metric_names
                if measured and all(name in row for row in measured)
            } if measured else None,
            "details": rows,
        }
    return output


def _direct_advisory_case(case: Dict[str, Any]) -> Dict[str, Any]:
    from app.core.config import settings

    original_provider = settings.llm_provider
    settings.llm_provider = "mock"
    try:
        return _direct_advisory_case_with_mock(case)
    finally:
        settings.llm_provider = original_provider


def _direct_advisory_case_with_mock(case: Dict[str, Any]) -> Dict[str, Any]:
    query = case["query"]
    explicit_crop = case.get("crop")
    location = case.get("location")
    stage = case.get("crop_stage")
    crop, intent, detected_stage = query_service.extract_context(
        query=query,
        explicit_crop=explicit_crop,
        explicit_stage=stage,
    )
    intents = query_service.extract_intents(query)
    query_crop = query_service.extract_query_crop(query)
    conflict = bool(explicit_crop and query_crop and query_crop != crop)
    chunks = retrieval_service.retrieve(
        query=query,
        crop=crop,
        top_k=4,
        intent=intent,
        intents=intents,
        growth_stage=detected_stage,
        location=location,
    )
    advisory, sources, grounded = asyncio.run(
        llm_service.generate_advisory(
            query=query,
            crop=crop or "",
            location=location,
            weather=None,
            chunks=chunks,
            crop_stage=detected_stage,
            intent=intent,
            intents=intents,
        )
    )
    supported, unsupported = llm_service.intent_coverage(
        query=query,
        crop=crop or "",
        location=location,
        chunks=chunks,
        crop_stage=detected_stage,
        intents=intents,
    )
    return {
        "detected_crop": crop,
        "detected_intents": intents,
        "detected_stage": detected_stage,
        "crop_conflict": conflict,
        "supported_intents": supported,
        "unsupported_intents": unsupported,
        "evidence_grounded": grounded,
        "source_count": len(sources),
        "advisory": advisory,
    }


def evaluate_cases(case_path: Optional[Path]) -> Dict[str, Any]:
    categories = ("crop_mismatch", "geographic_mismatch", "growth_stage_mismatch", "abstention")
    if case_path is None:
        return {
            category: {
                "status": "not_evaluated",
                "case_count": 0,
                "cases": [],
            }
            for category in categories
        }
    with case_path.open("r", encoding="utf-8") as handle:
        supplied = json.load(handle)
    if isinstance(supplied, dict):
        supplied = supplied.get("cases", [])

    result: Dict[str, Any] = {}
    for category in categories:
        category_cases = [
            case for case in supplied
            if case.get("category") == category
        ]
        evaluated = []
        for case in category_cases:
            actual = _direct_advisory_case(case)
            expected = case.get("expected")
            actual_value = {
                "crop_mismatch": actual["crop_conflict"],
                "geographic_mismatch": bool(actual["unsupported_intents"]),
                "growth_stage_mismatch": bool(actual["unsupported_intents"]),
                "abstention": not actual["evidence_grounded"],
            }[category]
            evaluated.append({
                "case_id": case.get("case_id"),
                "query": case["query"],
                "expected": expected,
                "actual": actual_value,
                "pass": actual_value == expected,
                "details": actual,
            })
        passed = sum(1 for case in evaluated if case["pass"])
        result[category] = {
            "status": "evaluated" if evaluated else "not_evaluated",
            "case_count": len(evaluated),
            "passed": passed,
            "failed": len(evaluated) - passed,
            "cases": evaluated,
        }
    return result


def write_outputs(output_dir: Path, retrieval: Dict[str, Any], cases: Dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "retrieval_metrics.json").write_text(
        json.dumps(retrieval, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for category in ("crop_mismatch", "geographic_mismatch", "growth_stage_mismatch", "abstention"):
        (output_dir / f"{category}_evaluation.json").write_text(
            json.dumps(cases[category], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        type=Path,
        help="Frozen adjudicated benchmark JSON. Metrics remain excluded if labels are not human-adjudicated.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        help="Optional JSON file containing mismatch and abstention evaluation cases.",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=ROOT_DIR / "data" / "evaluation" / "runs",
    )
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.run_root / timestamp
    if args.benchmark:
        retrieval = evaluate_retrieval(args.benchmark)
    else:
        retrieval = {
            "status": "not_evaluated",
            "reason": "No frozen adjudicated benchmark supplied.",
            "modes": {},
        }
    cases = evaluate_cases(args.cases)
    write_outputs(output_dir, retrieval, cases)
    print(json.dumps({
        "output_dir": str(output_dir),
        "retrieval_status": retrieval.get("status", "labeled_benchmark_processed"),
    }, indent=2))


if __name__ == "__main__":
    main()
