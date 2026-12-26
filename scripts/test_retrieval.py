"""
Baseline Retrieval Evaluation Script (Phase 2 — Semantic-Only).

Evaluates the existing ChromaDB semantic-only retrieval pipeline against
data/evaluation/benchmark_queries.json without modifying retrieval logic or
vector data.

Metrics computed (using expected_topics & expected_source/valid_sources as
proxy relevance labels — see METHODOLOGY in the saved JSON report):
- Query-level Hit Rate@K (binary: >=1 relevant chunk in top-K)
- Topic Recall@K (macro average fraction of expected_topics found across top-K)
- Precision@K (average fraction of retrieved top-K chunks that match crop + >=1 expected topic)
- MRR@K (Mean Reciprocal Rank of the first relevant chunk in top-K)
- Crop-filter accuracy (all retrieved chunks match requested crop)
- Source matching (Top-1 and Top-K against primary expected_source and valid_sources)
- Latency (ms): warmup time logged separately; mean/median/p95/min/max per query

Saves reproducible results to data/evaluation/baseline_retrieval_results.json.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import argparse
import json
import math
import statistics
import time

from app.core.config import settings
from app.services.retrieval_service import retrieval_service
from app.rag.vector_store import vector_store

DEFAULT_OUTPUT_PATH = settings.evaluation_dir / "baseline_retrieval_results.json"

METHODOLOGY_DOCUMENTATION = {
    "mode": "semantic_only_baseline",
    "embedding_model": settings.embedding_model_name,
    "chroma_collection": settings.chroma_collection_name,
    "chunk_relevance_proxy": (
        "A retrieved chunk is treated as relevant if chunk.crop matches the query crop "
        "(case-insensitive) AND chunk.text (lowercased) contains at least one term from expected_topics."
    ),
    "metrics": {
        "hit_rate_at_k": "Fraction of queries with >=1 relevant chunk in top-K.",
        "topic_recall_at_k_macro": (
            "Per-query fraction of expected_topics appearing anywhere in the concatenated "
            "top-K retrieved chunk texts, averaged across queries."
        ),
        "precision_at_k": (
            "Per-query (number of relevant chunks in top-K) / len(retrieved_chunks), "
            "averaged across queries."
        ),
        "mrr_at_k": (
            "Mean of reciprocal rank (1/rank, 1-indexed) of the first relevant chunk in top-K "
            "(0.0 if no relevant chunk appears in top-K)."
        ),
        "crop_filter_accuracy": (
            "Fraction of queries returning >=1 chunk where every returned chunk matches the target crop."
        ),
        "source_match_primary_top1_and_topk": (
            "Fraction of queries where primary expected_source matches rank-1 chunk or any top-K chunk."
        ),
        "source_match_valid_top1_and_topk": (
            "Fraction of queries where any source in valid_sources (or [expected_source]) matches "
            "rank-1 chunk or any top-K chunk."
        ),
        "latency_ms": (
            "Wall-clock time per retrieval_service.retrieve() call measured via time.perf_counter(). "
            "Initial embedding model load is timed separately as warmup_ms."
        ),
    },
    "limitations": [
        "No human-annotated chunk-level qrels exist yet; expected_topics substring matching is a proxy.",
        "Hit Rate@K using any() expected topic is optimistic because each query has 4-5 topics.",
        "Topic Recall@K uses raw lowercased text matching to reflect actual indexed text; "
        "U+03D0 ligature corruption in the 5 ICAR Kharif 2025 PDFs causes terms like 'whitefly' "
        "('whiteϐly') and 'flowering' ('ϐlowering') to miss exact substring matches.",
        "Some benchmark topics (e.g., magnaporthe oryzae, water tube, cono-weeding, planofix, "
        "exserohilum turcicum, 60 x 20, pod enlargement) are lexically absent from the indexed corpus.",
        "Small benchmark size (20 queries, 4 per crop) limits statistical precision.",
    ],
}


def compute_percentile(values: List[float], pct: float) -> float:
    """Compute linear percentile for a non-empty sorted/unsorted list."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def is_chunk_relevant(chunk_text: str, chunk_crop: str, expected_crop: str, expected_topics: List[str]) -> bool:
    """Proxy chunk-level relevance rule: crop match AND >=1 expected topic substring."""
    if (chunk_crop or "").lower() != expected_crop.lower():
        return False
    lower_text = (chunk_text or "").lower()
    return any(topic.lower() in lower_text for topic in expected_topics)


def score_query_results(
    item: Dict[str, Any],
    chunks: List[Any],
    top_k: int,
    latency_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute per-query Recall@K, Precision@K, MRR@K, crop accuracy, and source match."""
    qid = item["id"]
    crop = item["crop"]
    expected_topics = item.get("expected_topics", [])
    primary_source = item.get("expected_source")
    valid_sources = item.get("valid_sources") or ([primary_source] if primary_source else [])

    # Chunk-level proxy relevance flags
    rel_flags = [
        is_chunk_relevant(c.text, c.crop, crop, expected_topics) for c in chunks
    ]
    relevant_count = sum(1 for r in rel_flags if r)
    hit = relevant_count > 0

    # Topic-level recall across concatenated top-K text
    combined_text = " ".join((c.text or "").lower() for c in chunks)
    matched_topics = [t for t in expected_topics if t.lower() in combined_text]
    missing_topics = [t for t in expected_topics if t.lower() not in combined_text]
    topic_recall = (len(matched_topics) / len(expected_topics)) if expected_topics else 0.0

    # Precision@K (divided by actual retrieved count, or 0.0 if empty)
    precision_at_k = (relevant_count / len(chunks)) if chunks else 0.0

    # Reciprocal Rank@K
    first_rel_rank: Optional[int] = None
    for rank, is_rel in enumerate(rel_flags, start=1):
        if is_rel:
            first_rel_rank = rank
            break
    rr_at_k = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0

    # Crop filter accuracy
    crop_correct = bool(chunks) and all((c.crop or "").lower() == crop.lower() for c in chunks)

    # Source matching
    sources_in_topk = [c.source for c in chunks]
    top1_source = sources_in_topk[0] if sources_in_topk else None

    primary_src_top1 = (top1_source == primary_source) if primary_source else False
    primary_src_topk = (primary_source in sources_in_topk) if primary_source else False
    valid_src_top1 = (top1_source in valid_sources) if valid_sources else False
    valid_src_topk = any(s in valid_sources for s in sources_in_topk) if valid_sources else False

    return {
        "id": qid,
        "crop": crop,
        "category": item.get("category"),
        "query": item["query"],
        "chunks_retrieved": len(chunks),
        "relevant_chunks": relevant_count,
        "hit_at_k": hit,
        "matched_topics": matched_topics,
        "missing_topics": missing_topics,
        "topic_recall_at_k": round(topic_recall, 4),
        "precision_at_k": round(precision_at_k, 4),
        "first_relevant_rank": first_rel_rank,
        "reciprocal_rank_at_k": round(rr_at_k, 4),
        "crop_filter_correct": crop_correct,
        "expected_source": primary_source,
        "valid_sources": valid_sources,
        "top1_source": top1_source,
        "top1_page": chunks[0].page if chunks else None,
        "top1_score": chunks[0].score if chunks else None,
        "primary_source_match_top1": primary_src_top1,
        "primary_source_match_topk": primary_src_topk,
        "valid_source_match_top1": valid_src_top1,
        "valid_source_match_topk": valid_src_topk,
        "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
        "retrieved": [
            {
                "rank": idx,
                "source": c.source,
                "crop": c.crop,
                "page": c.page,
                "score": c.score,
                "relevant_proxy": rel_flags[idx - 1],
            }
            for idx, c in enumerate(chunks, start=1)
        ],
    }


def aggregate_metrics(details: List[Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    """Aggregate query-level results into overall and per-crop summary metrics."""
    n = len(details)
    if n == 0:
        return {}

    hits = sum(1 for d in details if d["hit_at_k"])
    crop_ok = sum(1 for d in details if d["crop_filter_correct"])
    pri_s1 = sum(1 for d in details if d["primary_source_match_top1"])
    pri_sk = sum(1 for d in details if d["primary_source_match_topk"])
    val_s1 = sum(1 for d in details if d["valid_source_match_top1"])
    val_sk = sum(1 for d in details if d["valid_source_match_topk"])

    mean_topic_recall = sum(d["topic_recall_at_k"] for d in details) / n
    mean_precision = sum(d["precision_at_k"] for d in details) / n
    mrr = sum(d["reciprocal_rank_at_k"] for d in details) / n

    latencies = [d["latency_ms"] for d in details if d.get("latency_ms") is not None]
    latency_summary = (
        {
            "mean_ms": round(statistics.mean(latencies), 2),
            "median_ms": round(statistics.median(latencies), 2),
            "p95_ms": compute_percentile(latencies, 95),
            "min_ms": round(min(latencies), 2),
            "max_ms": round(max(latencies), 2),
        }
        if latencies
        else {}
    )

    # Per-crop breakdown
    by_crop: Dict[str, Any] = {}
    crops = sorted(set(d["crop"] for d in details))
    for crop in crops:
        cd = [d for d in details if d["crop"] == crop]
        cn = len(cd)
        by_crop[crop] = {
            "queries": cn,
            f"hit_rate_at_{top_k}": round(sum(1 for d in cd if d["hit_at_k"]) / cn, 4),
            f"topic_recall_at_{top_k}": round(sum(d["topic_recall_at_k"] for d in cd) / cn, 4),
            f"precision_at_{top_k}": round(sum(d["precision_at_k"] for d in cd) / cn, 4),
            f"mrr_at_{top_k}": round(sum(d["reciprocal_rank_at_k"] for d in cd) / cn, 4),
            "valid_source_match_topk": round(
                sum(1 for d in cd if d["valid_source_match_topk"]) / cn, 4
            ),
        }

    return {
        "total_queries": n,
        "top_k": top_k,
        "hits": hits,
        f"hit_rate_at_{top_k}": round(hits / n, 4),
        f"hit_rate_at_{top_k}_percent": round((hits / n) * 100, 2),
        f"topic_recall_at_{top_k}_macro": round(mean_topic_recall, 4),
        f"topic_recall_at_{top_k}_macro_percent": round(mean_topic_recall * 100, 2),
        f"precision_at_{top_k}": round(mean_precision, 4),
        f"precision_at_{top_k}_percent": round(mean_precision * 100, 2),
        f"mrr_at_{top_k}": round(mrr, 4),
        "crop_filter_accuracy_count": crop_ok,
        "crop_filter_accuracy_percent": round((crop_ok / n) * 100, 2),
        "primary_source_match_top1_percent": round((pri_s1 / n) * 100, 2),
        f"primary_source_match_top{top_k}_percent": round((pri_sk / n) * 100, 2),
        "valid_source_match_top1_percent": round((val_s1 / n) * 100, 2),
        f"valid_source_match_top{top_k}_percent": round((val_sk / n) * 100, 2),
        "latency_ms": latency_summary,
        "by_crop": by_crop,
    }


def evaluate_retrieval(
    top_k: int = 5,
    mode: str = "semantic",
    rrf_k: Optional[int] = None,
    baseline_path: Optional[Path] = None,
    save_results: bool = True,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run benchmark queries against the selected retrieval mode (semantic, bm25, or hybrid)."""
    benchmark_file = settings.evaluation_dir / "benchmark_queries.json"
    if not benchmark_file.exists():
        print(f"Benchmark file not found at {benchmark_file}")
        return {}

    with open(benchmark_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    queries = data.get("queries", [])
    total_queries = len(queries)
    doc_count = vector_store.count()
    active_rrf_k = settings.rrf_k if rrf_k is None else rrf_k

    if output_path is None:
        filename = (
            "baseline_retrieval_results.json"
            if mode == "semantic"
            else f"{mode}_retrieval_results.json"
        )
        output_path = settings.evaluation_dir / filename

    print("=" * 92)
    title_mode = f"{mode.upper()} (rrf_k={active_rrf_k})" if mode == "hybrid" else mode.upper()
    print(f"AgriIntel AI — Retrieval Benchmark: {title_mode} (Top-{top_k})")
    print(f"ChromaDB Total Documents: {doc_count}")
    print(f"Benchmark Version:         {data.get('version', 'unknown')}")
    print(f"Total Benchmark Queries:   {total_queries}")
    print("=" * 92)

    if doc_count == 0:
        print("\n[Notice] Vector database is currently empty.")
        return {
            "total_queries": total_queries,
            "vector_count": 0,
            "hits": 0,
            "hit_rate": 0.0,
            "status": "empty_vector_store",
        }

    # Separate one-time model/index warmup from per-query latency
    t_warm_start = time.perf_counter()
    if mode in ("semantic", "hybrid"):
        _ = retrieval_service.embedding.embed_query("warmup query")
    if mode in ("bm25", "hybrid"):
        # Pre-warm per-crop BM25 indexes so cache-build time isn't conflated with query latency
        for crop in settings.supported_crops:
            _ = retrieval_service._get_bm25_index(crop)
    warmup_ms = round((time.perf_counter() - t_warm_start) * 1000.0, 2)
    print(f"Warmup (model/BM25 index): {warmup_ms} ms\n")

    print(
        f"{'ID':<12} | {'Crop':<9} | {'Hit':<5} | {'Topics':<6} | "
        f"{'P@K':<5} | {'RR@K':<5} | {'Src@1/K':<7} | {'ms':<6} | {'Top Source'}"
    )
    print("-" * 92)

    results_detail: List[Dict[str, Any]] = []
    for item in queries:
        t0 = time.perf_counter()
        chunks = retrieval_service.retrieve(
            query=item["query"],
            crop=item["crop"],
            top_k=top_k,
            mode=mode,
            rrf_k=active_rrf_k,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        scored = score_query_results(item=item, chunks=chunks, top_k=top_k, latency_ms=elapsed_ms)
        results_detail.append(scored)

        t_ratio = f"{len(scored['matched_topics'])}/{len(item.get('expected_topics', []))}"
        src_flag = (
            f"{'Y' if scored['valid_source_match_top1'] else 'N'}/"
            f"{'Y' if scored['valid_source_match_topk'] else 'N'}"
        )
        top_src_str = (
            f"{scored['top1_source']} (p.{scored['top1_page']}, {scored['top1_score']:.4f})"
            if scored["top1_source"]
            else "None"
        )
        print(
            f"{scored['id']:<12} | {scored['crop']:<9} | {str(scored['hit_at_k']):<5} | "
            f"{t_ratio:<6} | {scored['precision_at_k']:<5.2f} | "
            f"{scored['reciprocal_rank_at_k']:<5.2f} | {src_flag:<7} | "
            f"{scored['latency_ms']:<6.1f} | {top_src_str}"
        )

    summary = aggregate_metrics(results_detail, top_k=top_k)

    print("=" * 92)
    print(f"Hit Rate@{top_k} (Query Recall proxy): {summary['hits']}/{total_queries} ({summary[f'hit_rate_at_{top_k}_percent']}%)")
    print(f"Topic Recall@{top_k} (Macro):          {summary[f'topic_recall_at_{top_k}_macro_percent']}%")
    print(f"Precision@{top_k} (Proxy):             {summary[f'precision_at_{top_k}_percent']}%")
    print(f"MRR@{top_k} (Proxy):                   {summary[f'mrr_at_{top_k}']:.4f}")
    print(f"Crop Filter Accuracy:          {summary['crop_filter_accuracy_count']}/{total_queries} ({summary['crop_filter_accuracy_percent']}%)")
    print(
        f"Source Match (Primary):        Top-1 {summary['primary_source_match_top1_percent']}% | "
        f"Top-{top_k} {summary[f'primary_source_match_top{top_k}_percent']}%"
    )
    print(
        f"Source Match (Valid Sources):  Top-1 {summary['valid_source_match_top1_percent']}% | "
        f"Top-{top_k} {summary[f'valid_source_match_top{top_k}_percent']}%"
    )
    lat = summary["latency_ms"]
    print(
        f"Latency (excl. warmup):        mean={lat['mean_ms']} ms | median={lat['median_ms']} ms | "
        f"p95={lat['p95_ms']} ms | min={lat['min_ms']} ms | max={lat['max_ms']} ms"
    )

    comparison: Optional[Dict[str, Any]] = None
    if baseline_path and baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as bf:
            base = json.load(bf)
        bsum = base.get("summary", {})
        metrics_to_compare = [
            (f"hit_rate_at_{top_k}_percent", "Hit Rate@K (%)"),
            (f"topic_recall_at_{top_k}_macro_percent", "Topic Recall@K (%)"),
            (f"precision_at_{top_k}_percent", "Precision@K (%)"),
            (f"mrr_at_{top_k}", "MRR@K"),
            ("crop_filter_accuracy_percent", "Crop Filter Acc (%)"),
            ("primary_source_match_top1_percent", "Primary Src@1 (%)"),
            (f"primary_source_match_top{top_k}_percent", "Primary Src@K (%)"),
            ("valid_source_match_top1_percent", "Valid Src@1 (%)"),
            (f"valid_source_match_top{top_k}_percent", "Valid Src@K (%)"),
        ]
        comparison = {"baseline_file": str(baseline_path.name), "deltas": {}}
        print("\n--- Comparison vs Baseline ---")
        for key, label in metrics_to_compare:
            if key in bsum and key in summary:
                bval = bsum[key]
                cval = summary[key]
                delta = round(cval - bval, 4)
                comparison["deltas"][key] = {"baseline": bval, "current": cval, "delta": delta}
                print(f"  {label:<22}: baseline={bval} -> {mode}={cval} (delta={delta:+})")
        blat = bsum.get("latency_ms", {}).get("mean_ms")
        if blat is not None and "mean_ms" in lat:
            delta_ms = round(lat["mean_ms"] - blat, 2)
            comparison["deltas"]["latency_mean_ms"] = {
                "baseline": blat,
                "current": lat["mean_ms"],
                "delta": delta_ms,
            }
            print(f"  {'Mean Latency (ms)':<22}: baseline={blat} -> {mode}={lat['mean_ms']} (delta={delta_ms:+})")
    print("=" * 92)

    methodology = dict(METHODOLOGY_DOCUMENTATION)
    methodology["mode"] = f"{mode}_rrf_k_{active_rrf_k}" if mode == "hybrid" else mode
    if mode == "hybrid":
        methodology["rrf_k"] = active_rrf_k
        methodology["hybrid_candidate_k"] = max(top_k, settings.hybrid_candidate_k)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_file": str(benchmark_file.name),
        "benchmark_version": data.get("version"),
        "retrieval_mode": mode,
        "rrf_k": active_rrf_k if mode == "hybrid" else None,
        "vector_count": doc_count,
        "warmup_ms": warmup_ms,
        "methodology": methodology,
        "summary": summary,
        "comparison_vs_baseline": comparison,
        "details": results_detail,
    }

    if save_results:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Saved benchmark results to: {output_path}")

    return payload


def main():
    parser = argparse.ArgumentParser(description="AgriIntel AI Retrieval Benchmark")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve per query")
    parser.add_argument(
        "--mode",
        choices=["semantic", "bm25", "hybrid"],
        default="semantic",
        help="Retrieval mode to evaluate",
    )
    parser.add_argument("--rrf-k", type=int, default=None, help="Override RRF k parameter")
    parser.add_argument(
        "--baseline-file",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Baseline JSON results file for comparison",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save JSON results")
    parser.add_argument("--output", type=Path, default=None, help="JSON output path")
    args = parser.parse_args()
    baseline = args.baseline_file if args.mode != "semantic" else None
    evaluate_retrieval(
        top_k=args.top_k,
        mode=args.mode,
        rrf_k=args.rrf_k,
        baseline_path=baseline,
        save_results=not args.no_save,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
