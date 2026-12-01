"""Prepare an unjudged-only annotation sheet for current hybrid top-five results."""

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIGURATION = "D_current_hybrid_RRF"
FIELDS = [
    "query_id",
    "query",
    "crop",
    "intent",
    "passage_text",
    "source",
    "page",
    "rank",
    "final_relevance_label",
]


def _read_csv(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return rows, list(reader.fieldnames or [])


def _prepare_rows(
    results: List[Dict[str, str]],
    annotations: List[Dict[str, str]],
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    annotation_by_key = {}
    for row in annotations:
        key = (row.get("query_id", ""), row.get("chunk_id", ""))
        if key in annotation_by_key:
            raise ValueError(f"Duplicate row in full annotation sheet: {key}")
        annotation_by_key[key] = row

    configuration_rows = [
        row for row in results if row.get("configuration") == CONFIGURATION
    ]
    query_ids = [row.get("query_id", "") for row in configuration_rows]
    if len(configuration_rows) != 50 or len(set(query_ids)) != 50:
        raise ValueError(
            f"Expected 50 unique {CONFIGURATION} query rows; "
            f"found {len(configuration_rows)} rows and {len(set(query_ids))} IDs."
        )

    crop_counts = Counter(row.get("crop", "") for row in configuration_rows)
    if crop_counts != Counter(
        {"rice": 10, "cotton": 10, "maize": 10, "groundnut": 10, "soybean": 10}
    ):
        raise ValueError(f"Unexpected crop/query distribution: {dict(crop_counts)}")

    output_rows = []
    seen_pairs = set()
    already_finalized = Counter()
    selected_count = Counter()
    for result in configuration_rows:
        query_id = result["query_id"]
        chunk_ids = json.loads(result["retrieved_chunk_ids"])
        if len(chunk_ids) > 5 or len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(f"Invalid top-five ranking for query {query_id}.")

        for rank, chunk_id in enumerate(chunk_ids, start=1):
            key = (query_id, chunk_id)
            if key in seen_pairs:
                raise ValueError(f"Duplicate ranked passage for {key}.")
            seen_pairs.add(key)
            annotation = annotation_by_key.get(key)
            if annotation is None:
                raise ValueError(
                    f"Ranked passage {key} is missing from the full annotation sheet."
                )
            if (
                annotation.get("crop") != result.get("crop")
                or annotation.get("query") != result.get("query")
                or annotation.get("intent") != result.get("intent")
            ):
                raise ValueError(f"Annotation metadata does not match ranked query {key}.")
            label = (annotation.get("final_relevance_label") or "").strip()
            if label and label not in {"0", "1", "2"}:
                raise ValueError(f"Invalid final label for {key}: {label!r}")

            selected_count[result["crop"]] += 1
            if label in {"0", "1", "2"}:
                already_finalized[result["crop"]] += 1
                continue

            output_rows.append(
                {
                    "query_id": query_id,
                    "query": result["query"],
                    "crop": result["crop"],
                    "intent": result["intent"],
                    "passage_text": annotation["passage_text"],
                    "source": annotation["source_document"],
                    "page": annotation["page"],
                    "rank": str(rank),
                    "final_relevance_label": "",
                }
            )

    output_rows.sort(
        key=lambda row: (
            row["query_id"],
            int(row["rank"]),
        )
    )
    counts = {
        "queries": len(configuration_rows),
        "top_five_passages": len(seen_pairs),
        "already_finalized": sum(already_finalized.values()),
        "judgments_remaining": len(output_rows),
    }
    for crop in ("rice", "cotton", "maize", "groundnut", "soybean"):
        counts[f"{crop}_top_five_passages"] = selected_count[crop]
        counts[f"{crop}_already_finalized"] = already_finalized[crop]
        counts[f"{crop}_judgments_remaining"] = sum(
            row["crop"] == crop for row in output_rows
        )
    return output_rows, counts


def _write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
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
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-annotations",
        type=Path,
        default=ROOT_DIR / "data" / "evaluation" / "agriintel_annotation_sheet.csv",
    )
    parser.add_argument(
        "--query-results",
        type=Path,
        default=ROOT_DIR / "data" / "evaluation" / "agriintel_query_results.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR
        / "data"
        / "evaluation"
        / "agriintel_current_hybrid_unjudged_annotation.csv",
    )
    args = parser.parse_args()
    for path in (args.full_annotations, args.query_results):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation input does not exist: {path}")
    if args.output.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing annotation work: {args.output}"
        )

    annotations, annotation_fields = _read_csv(args.full_annotations)
    if not {"query_id", "chunk_id", "final_relevance_label"}.issubset(
        annotation_fields
    ):
        raise ValueError("Full annotation sheet is missing required label columns.")
    results, result_fields = _read_csv(args.query_results)
    if not {
        "query_id",
        "configuration",
        "crop",
        "query",
        "intent",
        "retrieved_chunk_ids",
    }.issubset(result_fields):
        raise ValueError("Query-results CSV is missing required ranking columns.")

    rows, counts = _prepare_rows(results, annotations)
    _write_csv(args.output, rows)
    counts["output_path"] = str(args.output.resolve())
    counts["label_policy"] = (
        "Existing final human labels were excluded from the sheet; all emitted "
        "final_relevance_label values are blank. No automatic labels were assigned."
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
