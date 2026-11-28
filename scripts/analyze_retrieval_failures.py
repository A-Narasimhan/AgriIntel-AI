"""Create a manual-review failure analysis from retrieval result artifacts."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.config import settings
from app.core.schemas import RetrievedChunk
from app.services.retrieval_service import RetrievalService


LOW_CONFIDENCE_SIMILARITY = 0.35


def _as_chunk(candidate: Dict[str, Any]) -> RetrievedChunk:
    return RetrievedChunk(
        text=candidate.get("text", ""),
        source=candidate.get("source") or "unknown",
        title="",
        crop=candidate.get("crop") or "general",
        page=candidate.get("page"),
        score=candidate.get("score"),
        chunk_id=candidate.get("chunk_id"),
    )


def _detail_line(detail: Dict[str, Any], reason: str, candidate: Dict[str, Any] = None) -> str:
    passage = (candidate or {}).get("text", "").replace("\n", " ")
    if len(passage) > 280:
        passage = passage[:280] + "..."
    return (
        f"- `{detail['query_id']}` ({detail['configuration']}, {detail['crop']}): "
        f"{reason}; chunk `{(candidate or {}).get('chunk_id') or 'none'}`; "
        f"source `{(candidate or {}).get('source') or 'unknown'}`, "
        f"page `{(candidate or {}).get('page') or 'unknown'}`; passage: {passage}"
    )


def analyze(result: Dict[str, Any]) -> Dict[str, List[str]]:
    issues = defaultdict(list)
    for detail in result.get("details", []):
        candidates = detail.get("retrieved_chunks", [])
        if not candidates:
            issues["no_results"].append(_detail_line(detail, "no results"))
        if len(candidates) < 5:
            issues["fewer_than_five"].append(
                _detail_line(detail, f"{len(candidates)} result(s)")
            )
        normalized = [
            " ".join((candidate.get("text") or "").lower().split())
            for candidate in candidates
        ]
        duplicates = [text for text, count in Counter(normalized).items() if text and count > 1]
        if duplicates:
            issues["duplicates"].append(
                _detail_line(detail, f"{len(duplicates)} duplicate passage group(s)", candidates[0])
            )
        for candidate in candidates:
            chunk = _as_chunk(candidate)
            if chunk.crop.lower() != detail["crop"].lower():
                issues["wrong_crop"].append(
                    _detail_line(detail, f"returned crop `{chunk.crop}`", candidate)
                )
            if not RetrievalService._matches_intent(
                chunk, detail.get("intent"), detail["query"]
            ):
                issues["wrong_intent"].append(
                    _detail_line(detail, "does not match the query intent", candidate)
                )
            if _stage_terms_missing(chunk.text, detail.get("growth_stage") or ""):
                issues["wrong_growth_stage"].append(
                    _detail_line(detail, "no requested growth-stage terms", candidate)
                )
            if (candidate.get("score") is not None
                    and candidate["score"] < LOW_CONFIDENCE_SIMILARITY):
                issues["low_confidence"].append(
                    _detail_line(detail, f"similarity {candidate['score']}", candidate)
                )
            if not candidate.get("source") or not candidate.get("page"):
                issues["missing_citations"].append(
                    _detail_line(detail, "missing source or page", candidate)
                )
        if detail["configuration"] == "D_full_proposed" and detail.get("reranker_status") in {
            "unavailable", "failed"
        }:
            issues["reranking_failures"].append(
                _detail_line(detail, f"reranker status `{detail['reranker_status']}`")
            )
    return dict(issues)


def _stage_terms_missing(text: str, stage: str) -> bool:
    if not stage:
        return False
    terms = [term for term in stage.lower().replace("/", " ").split() if len(term) > 3]
    return not any(term in text.lower() for term in terms)


def write_report(result_path: Path, output_path: Path) -> None:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    issues = analyze(result)
    lines = [
        "# Retrieval Failure Analysis",
        "",
        f"Source: `{result_path}`",
        f"Queries: {result.get('query_count', 0)}; configurations: {result.get('configuration_count', 0)}",
        "",
        "This report is diagnostic, not a relevance ground truth. Wrong-intent and "
        "wrong-stage flags are heuristic review queues; human annotation remains authoritative.",
        "",
        f"Low-confidence threshold: similarity < {LOW_CONFIDENCE_SIMILARITY}.",
        "",
    ]
    labels = {
        "no_results": "Queries returning no results",
        "fewer_than_five": "Queries with fewer than five results",
        "duplicates": "Duplicate results",
        "wrong_crop": "Wrong-crop results",
        "wrong_intent": "Wrong-intent results",
        "wrong_growth_stage": "Wrong-growth-stage results",
        "low_confidence": "Low-confidence results",
        "missing_citations": "Missing source citations",
        "reranking_failures": "Reranking failures",
    }
    for key, label in labels.items():
        rows = issues.get(key, [])
        lines.extend([f"## {label} ({len(rows)})", ""])
        lines.extend(rows or ["- None detected."])
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    result_path = settings.evaluation_dir / "retrieval_results.json"
    output_path = settings.evaluation_dir / "RETRIEVAL_FAILURE_ANALYSIS.md"
    write_report(result_path, output_path)
    print(output_path)
