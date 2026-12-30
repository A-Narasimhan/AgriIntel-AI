"""Deterministic evaluation logger for POST /advisory.

Runs a configured query set against the FastAPI /advisory endpoint via TestClient,
captures grounding/guardrail diagnostics and latency, and writes CSV + JSONL logs.

Examples:
    python scripts/eval_advisory_system.py --mode offline
    python scripts/eval_advisory_system.py --mode groq-guarded --out-dir evaluation/system_eval
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services.dataset_service import dataset_service

DEFAULT_QUERIES: List[Dict[str, Any]] = [
    {
        "crop": "soybean",
        "query": "How to identify yellow mosaic virus symptoms in soybean?",
        "crop_stage": "vegetative",
        "location": "Indore",
    },
    {
        "crop": "rice",
        "query": "How to manage blast disease in rice?",
        "crop_stage": "tillering",
        "location": "Warangal",
    },
    {
        "crop": "cotton",
        "query": "How to manage pink bollworm in cotton?",
        "crop_stage": "boll formation",
        "location": "Warangal",
    },
    {
        "crop": "groundnut",
        "query": "How to manage Tikka leaf spot in groundnut?",
        "crop_stage": "vegetative",
        "location": "Guntur",
    },
    {
        "crop": "maize",
        "query": "How to manage fall armyworm in maize?",
        "crop_stage": "vegetative",
        "location": "Warangal",
    },
]

CSV_FIELDS = [
    "crop",
    "intent",
    "crop_stage",
    "status_code",
    "evidence_grounded",
    "evidence_status",
    "source_pages",
    "rejected_claims_count",
    "citation_rejections_count",
    "latency_ms",
    "error",
]


def load_queries(queries_path: Path | None) -> List[Dict[str, Any]]:
    """Load queries from JSON or JSONL, or fall back to the 5-crop smoke set."""
    if queries_path is None:
        return list(DEFAULT_QUERIES)
    raw = queries_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if queries_path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    parsed = json.loads(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("queries"), list):
        return parsed["queries"]
    if isinstance(parsed, list):
        return parsed
    raise ValueError(f"Unsupported query file format: {queries_path}")


def run_evaluation(
    queries: List[Dict[str, Any]],
    mode: str,
    keep_db: bool = False,
) -> List[Dict[str, Any]]:
    """Execute queries against POST /advisory and collect structured metrics."""
    original_provider = settings.llm_provider
    if mode == "offline":
        settings.llm_provider = "mock"
    elif mode == "groq-guarded":
        settings.llm_provider = "groq"

    rows: List[Dict[str, Any]] = []
    client = TestClient(app)

    try:
        db_ctx = (
            patch.object(dataset_service, "log_interaction", return_value=None)
            if not keep_db
            else _NullContext()
        )
        with db_ctx:
            for item in queries:
                payload = {
                    "query": item["query"],
                    "crop": item.get("crop"),
                    "location": item.get("location"),
                    "crop_stage": item.get("crop_stage"),
                }
                if item.get("cv_context") is not None:
                    payload["cv_context"] = item["cv_context"]

                started = time.perf_counter()
                error_msg = ""
                status_code = 0
                record: Dict[str, Any] = {
                    "crop": item.get("crop") or "",
                    "intent": "",
                    "crop_stage": item.get("crop_stage") or "",
                    "status_code": 0,
                    "evidence_grounded": False,
                    "evidence_status": "",
                    "source_pages": [],
                    "rejected_claims_count": 0,
                    "citation_rejections_count": 0,
                    "latency_ms": 0.0,
                    "error": "",
                    "query": item["query"],
                    "mode": mode,
                }
                try:
                    response = client.post("/advisory", json=payload)
                    status_code = response.status_code
                    record["status_code"] = status_code
                    if status_code == 200:
                        data = response.json()
                        trace_gen = (
                            (data.get("retrieval_trace") or {}).get("advisory_generation")
                            or {}
                        )
                        pages = [
                            src.get("page")
                            for src in (data.get("sources") or [])
                            if src.get("page") is not None
                        ]
                        record.update({
                            "crop": data.get("crop", record["crop"]),
                            "intent": data.get("intent", ""),
                            "crop_stage": data.get("crop_stage") or record["crop_stage"],
                            "evidence_grounded": bool(data.get("evidence_grounded")),
                            "evidence_status": data.get("evidence_status", ""),
                            "source_pages": pages,
                            "rejected_claims_count": int(
                                trace_gen.get("rejected_claims_count") or 0
                            ),
                            "citation_rejections_count": int(
                                trace_gen.get("citation_rejections_count") or 0
                            ),
                            "advisory_state": data.get("advisory_state", ""),
                            "generation_method": trace_gen.get("method") or "",
                            "fallback_reason": trace_gen.get("fallback_reason") or "",
                        })
                    else:
                        error_msg = response.text[:300]
                except Exception as exc:  # pragma: no cover - defensive runtime logging
                    error_msg = f"{type(exc).__name__}: {exc}"

                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                record["latency_ms"] = elapsed_ms
                record["error"] = error_msg
                rows.append(record)
    finally:
        settings.llm_provider = original_provider

    return rows


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _percentile(values: List[float], pct: float) -> float:
    """Compute linear-interpolated percentile for a non-empty sorted list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return round(ordered[low], 2)
    weight = idx - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 2)


def compute_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute concise grounding, latency, and rejection summary metrics."""
    total = len(rows)
    grounded_count = sum(1 for row in rows if row.get("evidence_grounded") is True)
    latencies = [float(row.get("latency_ms") or 0.0) for row in rows]
    return {
        "total": total,
        "grounded_rate": round(grounded_count / total, 4) if total else 0.0,
        "p50_latency_ms": _percentile(latencies, 50.0),
        "p95_latency_ms": _percentile(latencies, 95.0),
        "total_rejected_claims": sum(
            int(row.get("rejected_claims_count") or 0) for row in rows
        ),
        "total_citation_rejections": sum(
            int(row.get("citation_rejections_count") or 0) for row in rows
        ),
    }


def write_outputs(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    prefix: str,
) -> tuple[Path, Path, Path]:
    """Write deterministic JSONL, CSV, and summary.json evaluation artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{prefix}.jsonl"
    csv_path = out_dir / f"{prefix}.csv"
    summary_path = out_dir / "summary.json"

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for row in rows:
            jf.write(json.dumps(row, ensure_ascii=False) + "\n")

    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            csv_row = {field: row.get(field, "") for field in CSV_FIELDS}
            csv_row["source_pages"] = ",".join(
                str(page) for page in (row.get("source_pages") or [])
            )
            writer.writerow(csv_row)

    summary = compute_summary(rows)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return jsonl_path, csv_path, summary_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic AgriIntel /advisory evaluation logger."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "groq-guarded"),
        default="offline",
        help="offline forces mock deterministic synthesis; groq-guarded uses Groq with grounding guardrails.",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=None,
        help="Optional JSON or JSONL file of queries. Defaults to the 5-crop baseline set.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "evaluation" / "system_eval",
        help="Output directory for CSV and JSONL logs.",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Output filename prefix (defaults to advisory_eval_<mode>).",
    )
    parser.add_argument(
        "--keep-db",
        action="store_true",
        help="Allow /advisory to write interactions to SQLite (disabled by default during eval).",
    )
    args = parser.parse_args()

    queries = load_queries(args.queries)
    prefix = args.prefix or f"advisory_eval_{args.mode.replace('-', '_')}"
    rows = run_evaluation(queries, mode=args.mode, keep_db=args.keep_db)
    jsonl_path, csv_path, summary_path = write_outputs(rows, args.out_dir, prefix)
    summary = compute_summary(rows)

    print(f"Executed {len(rows)} queries in mode={args.mode}")
    for row in rows:
        print(
            f"  {row['crop']:<10} status={row['status_code']} "
            f"grounded={row['evidence_grounded']} ev={row['evidence_status']} "
            f"pages={row['source_pages']} latency={row['latency_ms']}ms"
        )
    print(f"Summary: {json.dumps(summary)}")
    print(f"JSONL:   {jsonl_path}")
    print(f"CSV:     {csv_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
