"""Generate a human annotation CSV from fresh retrieval candidates."""

import csv
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.config import settings
from scripts.evaluate_retrieval import evaluate


FIELDNAMES = [
    "Query ID",
    "Farmer query",
    "Crop",
    "Intent",
    "Growth stage",
    "Candidate chunk ID",
    "Candidate passage",
    "Source document",
    "Page",
    "Relevance label (0, 1, 2)",
    "Reviewer notes",
]


def write_template(output_path: Path) -> int:
    result = evaluate(
        settings.evaluation_dir / "retrieval_benchmark.json",
        rerank_enabled=False,
    )
    rows = []
    for detail in result["details"]:
        for candidate in detail["retrieved_chunks"]:
            rows.append({
                "Query ID": detail["query_id"],
                "Farmer query": detail["query"],
                "Crop": detail["crop"],
                "Intent": next(
                    item["intent"]
                    for item in _benchmark_queries()
                    if item["query_id"] == detail["query_id"]
                ),
                "Growth stage": next(
                    item.get("growth_stage", "")
                    for item in _benchmark_queries()
                    if item["query_id"] == detail["query_id"]
                ),
                "Candidate chunk ID": candidate["chunk_id"] or "",
                "Candidate passage": candidate["text"],
                "Source document": candidate["source"] or "",
                "Page": candidate["page"] or "",
                "Relevance label (0, 1, 2)": "",
                "Reviewer notes": "",
            })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _benchmark_queries():
    import json

    with (settings.evaluation_dir / "retrieval_benchmark.json").open(
        "r", encoding="utf-8"
    ) as handle:
        return json.load(handle)["queries"]


if __name__ == "__main__":
    output = settings.evaluation_dir / "retrieval_annotation_template.csv"
    print(f"wrote_rows={write_template(output)}")
    print(f"output={output}")
