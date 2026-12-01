# Provisional AI-Evaluated Current Hybrid RRF Results

**Status: PROVISIONAL.** The 201 pending query-passage pairs were evaluated with a deterministic lexical/rule-based automated method using actual query and passage text. These are AI-generated heuristic suggestions, **not human-verified ground truth**. Three pre-existing human-final labels were retained unchanged and used in combined metrics. No standard corpus-wide Recall@5 is claimed.

## Overall and per-crop retrieval metrics

Metrics treat grades 1 and 2 as relevant. MRR@5 and Precision@5 are macro-averaged over all 50 benchmark queries; empty/no-relevant queries contribute zero. Precision@5 uses a fixed denominator of five, including when fewer than five passages were returned.

| Crop | Queries | Returned passages | AI-labeled pending pairs | MRR@5 (provisional) | Precision@5 (provisional) | Empty-result queries | Retrieval latency, ms (mean +/- sample SD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rice | 10 | 46 | 43 | 1.0000 | 0.8400 | 0 | 1776.077 +/- 112.475 |
| Cotton | 10 | 36 | 36 | 1.0000 | 0.5600 | 0 | 1628.173 +/- 76.157 |
| Maize | 10 | 45 | 45 | 0.9000 | 0.8600 | 1 | 1782.207 +/- 122.682 |
| Groundnut | 10 | 40 | 40 | 0.8333 | 0.6400 | 1 | 1756.344 +/- 149.742 |
| Soybean | 10 | 37 | 37 | 0.7033 | 0.5400 | 1 | 1761.045 +/- 113.414 |
| **Overall** | **50** | **204** | **201** | **0.8873** | **0.6880** | **3** | **1740.769 +/- 129.108** |

**AI label distribution (0/1/2):** 31/114/56. **Retained human labels (0/1/2):** 1/0/2. Combined: 172 relevant labels among 204 returned passages; this is not accuracy and not an independent recall denominator.

### Recall limitation

Standard corpus-wide Recall@5 is **not established**: only passages returned by D-only own top-five pool are judged, so relevant passages not retrieved are unknown. Pool-relative recall would be 1.0 by construction for this top-five-only pool and is not presented as meaningful. The separate 604-pair all-configuration pool is incomplete and is not substituted.

## Method

A deterministic local rubric compares each real query with its retrieved passage and metadata. It examines crop/source applicability and crop conflict, query-term and named-topic overlap, intent-topic evidence, and explicitly requested details (threshold, symptoms, treatment, timing, spacing, maturity). Grades are 0 = not relevant, 1 = partially relevant, 2 = highly relevant; grades 1 and 2 count as relevant. Crop, stage and geography are assessed only where the actual query/passage states them; the benchmark does not consistently name a location. This is neither a human review nor a trained/validated semantic judge.

## Experimental setup and reproducibility

- Benchmark: `data\evaluation\retrieval_benchmark.json`, 50 queries, 10 each for rice, cotton, maize, groundnut and soybean.
 - Active configuration: `D_current_hybrid_RRF`, enhanced semantic + lexical RRF, crop/intent/stage controls enabled, cross-encoder disabled.
- Retrieval: top-k 5; 204 passages returned across 50 queries; 3 empty-result queries.
- Index/model: read-only local Chroma `agri_knowledge`, 1,483 live vectors; `sentence-transformers/all-MiniLM-L6-v2` on CPU. No database or application files were modified.
- Latency: 3 timed trials per query after warmup; 150 observations for D; 1,740.769 +/- 129.108 ms mean +/- sample SD. Latency is not a quality measure.
- Judgment inputs: 201 pending D-only pairs plus 3 existing finalized human judgments matched from the complete pool; AI and human provenance remain separate.
- Reproduce with `python scripts/evaluation/score_hybrid_ai_annotations.py` from repository root. The JSON includes the generated CSV SHA-256.

## Limitations

1. Lexical rules can miss paraphrases or over-credit word overlap; no independent expert review or inter-annotator agreement was run.
2. The 201 AI labels are provisional suggestions. Review them before publication or product-quality claims.
3. MRR@5 and Precision@5 depend on these unverified suggestions and must keep the provisional AI-evaluated label.
4. Standard corpus-wide recall is unavailable; pool-relative recall is intentionally not presented as meaningful.
5. No response faithfulness, answer accuracy, live-LLM generation quality, weather impact, agronomic validity, field outcomes, yield, water savings, farmer adoption or irrigation prediction accuracy was measured.
6. CottonBot and AgriIntel results are not like-for-like: corpus, queries, labels, top-k definitions and experimental conditions are not matched.
