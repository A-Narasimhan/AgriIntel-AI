"""Compare offline and groq-guarded eval summary.json files as a Markdown table.

Example:
    python scripts/compare_eval_runs.py `
        --offline data/evaluation/runs/baseline_offline/summary.json `
        --groq data/evaluation/runs/baseline_groq/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

METRICS = (
    ("total", "Queries (`total`)"),
    ("grounded_rate", "`grounded_rate`"),
    ("p50_latency_ms", "`p50_latency_ms`"),
    ("p95_latency_ms", "`p95_latency_ms`"),
    ("total_rejected_claims", "`total_rejected_claims`"),
    ("total_citation_rejections", "`total_citation_rejections`"),
)


def load_summary(path: Path) -> Dict[str, Any]:
    """Load a summary.json artifact emitted by eval_advisory_system.py."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def format_markdown_table(offline: Dict[str, Any], groq: Dict[str, Any]) -> str:
    """Format a compact IEEE/paper-ready Markdown comparison table."""
    lines = [
        "| Metric | Offline Deterministic | Groq Guarded |",
        "|---|---:|---:|",
    ]
    for key, label in METRICS:
        lines.append(f"| {label} | {offline.get(key, 'N/A')} | {groq.get(key, 'N/A')} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare offline vs groq-guarded advisory eval summary.json files."
    )
    parser.add_argument(
        "--offline",
        type=Path,
        required=True,
        help="Path to offline summary.json.",
    )
    parser.add_argument(
        "--groq",
        type=Path,
        required=True,
        help="Path to groq-guarded summary.json.",
    )
    args = parser.parse_args()

    offline = load_summary(args.offline)
    groq = load_summary(args.groq)
    print(format_markdown_table(offline, groq))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
