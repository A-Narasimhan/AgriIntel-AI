# AgriIntel AI Numerical Evaluation

Prepared for the December 3 project presentation. Evaluation run: **December 1,
2026** (local runtime timestamp in `agriintel_final_metrics.json`).

## Executive comparison

| Metric | CottonBot paper result supplied for comparison | AgriIntel result | Status |
|---|---:|---:|---|
| MRR | 0.8855 (FAISS, all-MiniLM-L6-v2; supplied Table 3 row) | **Not yet evaluated** | 19 of 604 pooled passage pairs have final human labels; full query pools are incomplete. AgriIntel reports MRR@5. |
| Recall@5 | 0.9476 (same row) | **Not yet evaluated** | 585 candidate pairs still need final human review. |
| Precision@5 | 0.9285 (same row) | **Not yet evaluated** | 585 candidate pairs still need final human review. |
| Faithfulness | 0.9681 (Llama 3.1 8B; supplied Table 4) | **Not measured** | Current provider is `mock`; no validated reference-answer set. |
| Cosine similarity | 0.9523 (Llama 3.1 8B; supplied Table 4) | **Not measured** | No human-validated reference answers. |
| Generation latency | 6.2 s (Llama 3.1 8B; supplied Table 4) | **Not measured for an LLM** | Deterministic mock synthesis was 147.759 ± 116.821 ms; this is not comparable to model generation. |
| Retrieval latency | Not stated in the supplied CottonBot tables | **1,740.769 ± 129.108 ms** | Current hybrid RRF retrieval only; latency, not a quality score. |
| Irrigation prediction | Up to 98% R²; other reported figures below | **Not implemented / not measured** | No soil-moisture sensors, LSTM predictor, or sensor-based decision study. |

CottonBot values in this document are the figures supplied in the task brief.
The publisher full text and its tables/methods were not independently
accessible during this run. Verify the values and their experimental context
against the published article before presenting them as independently checked.
The DOI is [10.1016/j.atech.2025.101640](https://doi.org/10.1016/j.atech.2025.101640).
No performance superiority or like-for-like comparison is claimed.

## AgriIntel protocol and runtime

- **Benchmark:** 50 queries, balanced at 10 each for rice, cotton, maize,
  groundnut, and soybean. Intents: disease 9, irrigation 7, cultivation 5,
  weed 5, nutrient management 7, seed selection 4, harvesting 5, crop growth
  3, and pest 5.
- **Index:** read-only query against the existing ChromaDB `agri_knowledge`
  collection; 1,483 live vectors. The collection was not rebuilt. The indexed
  chunk-ID SHA-256 and benchmark SHA-256 are in the metrics JSON.
- **Embedding/runtime:** `sentence-transformers/all-MiniLM-L6-v2`, CPU.
  Python 3.13.5, Windows 11, 12 logical CPUs, CUDA unavailable.
- **Generation:** effective provider `mock`; the configured Groq model
  `llama-3.1-8b-instant` is not active. Groq, OpenAI, and Gemini key-presence
  checks were all false; no credentials were printed. Cross-encoder reranking
  is disabled.
- **Trials:** three timed repetitions per query/configuration, after one
  unmeasured warmup per configuration. Each retrieval configuration has 150
  timing observations. Rankings were stable across all 50 queries in each
  configuration.
- **Judgments:** 0 = not relevant, 1 = partially relevant, 2 = highly
  relevant; labels 1 and 2 count as relevant. Only existing
  `final_relevance_label` values were reused after matching query, crop, and
  normalized passage text to one unique live chunk. Suggested and heuristic
  labels were excluded. The 19 reused final labels comprise 12 label-0, 3
  label-1, and 4 label-2 judgments.
- **Metric protocol:** MRR@5 is reciprocal rank of the first relevant passage
  within five; Recall@5 divides relevant unique results in the top five by all
  human-labeled relevant passages in that query's pooled candidate set;
  Precision@5 divides relevant unique top-five results by five. Metrics are
  macro-averaged over queries. Final benchmark metrics remain null until all
  50 query pools are fully judged. CottonBot's exact formulas, judgment pool,
  dataset, reference answers, repetitions, hardware, and irrigation test
  sample sizes were not independently available, so protocol equivalence is
  not asserted.

## Retrieval latency and metrics

All values below are **latency only**: milliseconds, mean ± sample standard
deviation across 150 timed observations. Metrics are not inferred from latency.

| Configuration | Retrieval path | Mean latency (ms) | Sample SD (ms) | Final MRR@5 / Recall@5 / Precision@5 |
|---|---|---:|---:|---|
| A — semantic baseline | Semantic; no crop/intent/stage filters | 83.722 | 17.566 | Not yet evaluated |
| B — semantic crop-aware | Semantic + crop filter | 176.935 | 47.528 | Not yet evaluated |
| C — semantic crop/intent/stage | Semantic + crop, intent, and stage controls | 153.433 | 48.093 | Not yet evaluated |
| D — current hybrid RRF | Semantic + lexical + RRF; crop, intent, and stage controls; no reranker | 1,740.769 | 129.108 | Not yet evaluated |
| E — lexical-only | Local lexical retrieval | 11.995 | 2.586 | Not yet evaluated |

The current hybrid RRF returned 204 passages for the 50 queries in the measured
ranking (fewer than five for some queries) and had three empty-result queries.
It surfaced two passages already labeled relevant, but that is only a partial
observation from the existing 19 labels and is **not** a relevance rate or
retrieval metric. The latency path is local; it excludes network weather calls,
HTTP transport, and SQLite persistence.

### Primary-configuration annotation status

The separate file
`data/evaluation/agriintel_current_hybrid_unjudged_annotation.csv` contains
only currently unjudged results from `D_current_hybrid_RRF`. Of its 204
returned passages, 3 exactly matched already-finalized human labels (all rice);
the remaining **201 require human judgments**.

| Crop | D top-five passages returned | Existing final labels reused | Human judgments remaining |
|---|---:|---:|---:|
| Rice | 46 | 3 | 43 |
| Cotton | 36 | 0 | 36 |
| Maize | 45 | 0 | 45 |
| Groundnut | 40 | 0 | 40 |
| Soybean | 37 | 0 | 37 |
| **Total** | **204** | **3** | **201** |

This primary-configuration sheet is separate from, and does not replace, the
604-pair all-configuration sheet (585 outstanding judgments). The latter
remains the broader ablation follow-up.

**Recall limitation:** judgments restricted to a system's own top-five
retrieved passages can support MRR@5 and Precision@5, but cannot establish a
corpus-wide Recall@5 denominator because relevant passages not retrieved by
that system remain unjudged. Any future recall value must use an independently
defined relevant-passage set or be explicitly reported as pool-relative recall
with its candidate pool stated. No D-only quality metrics are calculated yet.

### Per-crop results

Each crop has 10 benchmark queries. “Retrieved” is the count of passages
returned by configuration D in the measured ranking, not a relevant-passage
count. “Known relevant hits” includes only the currently labeled subset; zero
means no already-labeled relevant passage was encountered, **not** that the
crop had no relevant passages. Full relevant-passage counts and retrieval
quality metrics remain unavailable for every crop. End-to-end values are the
offline local mock-advisory pipeline, not HTTP/API response time.

| Crop | Queries | D passages returned | Pooled candidates | Final labels / pending | Known relevant hits (partial only) | D retrieval latency (ms, mean ± SD) | End-to-end offline latency (ms, mean ± SD) | No-safe / limited-evidence states |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rice | 10 | 46 | 124 | 19 / 105 | 2 | 1,776.077 ± 112.475 | 2,100.832 ± 208.116 | 1 / 1 |
| Cotton | 10 | 36 | 117 | 0 / 117 | 0 | 1,628.173 ± 76.157 | 1,850.236 ± 245.811 | 6 / 0 |
| Maize | 10 | 45 | 125 | 0 / 125 | 0 | 1,782.207 ± 122.682 | 2,161.903 ± 221.592 | 2 / 1 |
| Groundnut | 10 | 40 | 115 | 0 / 115 | 0 | 1,756.344 ± 149.742 | 1,959.365 ± 532.594 | 2 / 2 |
| Soybean | 10 | 37 | 123 | 0 / 123 | 0 | 1,761.045 ± 113.414 | 1,895.109 ± 124.937 | 3 / 1 |
| **Total** | **50** | **204** | **604** | **19 / 585** | **2** | **1,740.769 ± 129.108** | **1,993.489 ± 319.905** | **14 / 5** |

Candidate-pool size varies by crop because it is the union of top-five results
from five configurations, plus eligible previously finalized passages. The
offline advisory behavior counts are descriptive system outputs only: 14
queries produced a `no_safe_recommendation` state, 5 a
`limited_evidence_precaution` state, and 31 were evidence-grounded in the
single recorded pass. These are not judged answer-quality or agronomic
validity results.

## Generation, abstention, and irrigation

The mock path's deterministic synthesis measured **147.759 ± 116.821 ms** over
150 trials. The offline local advisory pipeline measured **1,993.489 ±
319.905 ms** over 150 trials. Per-crop values are available in
`agriintel_final_metrics.json`. The offline pipeline comprises query
understanding, current hybrid retrieval, deterministic synthesis, and evidence
coverage. It does not call a live LLM, make weather network requests, persist
an interaction, or include HTTP transport. Neither mock timing is a CottonBot
generation-latency comparison.

AgriIntel faithfulness and cosine similarity are null/not measured: no real
LLM provider was active and no validated reference-answer set exists. A valid
provider/credential and human-validated reference answers are needed before
those measurements can be run.

| CottonBot irrigation figure supplied in brief | AgriIntel equivalent |
|---|---|
| Hybrid LSTM soil-moisture forecasting: up to 98% R² | Not implemented; no soil-moisture sensor inputs or LSTM predictor. |
| One-day-ahead MAE below 1.0 versus 1.4 for manual estimates | Not implemented or measured; units and test details were not independently verifiable. |
| One-day irrigation-decision agreement: 100% for both methods against sensor decisions in the reported test | Not implemented or measured; no sensor-based decision study. |
| Cotton irrigation threshold: 45 kPa | No CottonBot threshold implemented. |
| Example: 52.3 kPa weighted root-zone tension, no forecast rain, apply 0.75 inches within 24 hours | Paper example only; not an AgriIntel result. |

AgriIntel can retrieve irrigation guidance and may use Open-Meteo weather
context in the application, but this evaluation made no weather calls and
measured no soil-moisture prediction or irrigation decision accuracy.

## CottonBot values transcribed from the task brief

### Retrieval — supplied Table 3

Metrics are unitless. These values are transcribed, not independently verified
against the publisher's article.

| Embedding | Chroma MRR | Chroma Recall@5 | Chroma Precision@5 | FAISS MRR | FAISS Recall@5 | FAISS Precision@5 |
|---|---:|---:|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | 0.8715 | 0.9375 | 0.9175 | 0.8855 | 0.9476 | 0.9285 |
| jina-embeddings-v2-base-en | 0.8252 | 0.9052 | 0.9015 | 0.8332 | 0.9114 | 0.9193 |
| intfloat/e5-base | 0.8125 | 0.8945 | 0.8845 | 0.8225 | 0.9045 | 0.8963 |
| BAAI/bge-base-en-v1.5 | 0.8750 | 0.9045 | 0.9045 | 0.8805 | 0.9095 | 0.9110 |
| e5-mistral-7b-instruct | 0.8610 | 0.8715 | 0.8375 | 0.8716 | 0.8934 | 0.8645 |
| BAAI/bge-m3 | 0.8455 | 0.8700 | 0.8300 | 0.8653 | 0.8860 | 0.8605 |

### Generation — supplied Table 4

Faithfulness and cosine similarity are unitless; generation time is seconds.

| LLM | Parameters | Faithfulness | Cosine similarity | Average generation time |
|---|---:|---:|---:|---:|
| Llama 3.1 | 8B | 0.9681 | 0.9523 | 6.2 s |
| Llama 3 | 8B | 0.9617 | 0.9517 | 6.2 s |
| Llama 2 | 7B | 0.8088 | 0.7983 | 4.5 s |
| Phi 3 | 3.8B | 0.8792 | 0.8492 | 2.3 s |
| Mistral | 7.2B | 0.8945 | 0.8977 | 5.3 s |
| DeepSeek-R1 | 7.6B | 0.9412 | 0.9388 | 6.4 s |
| Gemma 3 | 4.3B | 0.8529 | 0.8641 | 3.4 s |

## Artifacts and validation

- `data/evaluation/agriintel_final_metrics.json` — environment, configuration,
  protocol, candidate-pool coverage, per-configuration/per-crop latency,
  advisory states, and explicit nulls for unavailable metrics.
- `data/evaluation/agriintel_query_results.csv` — 250 rows (50 queries × five
  configurations), three latency observations per row; no quality metric is
  populated while judgments are incomplete.
- `data/evaluation/agriintel_annotation_sheet.csv` — 604 unique pooled
  query-passage pairs: the 19 eligible existing final labels are retained and
  585 pairs remain for human review.
- `data/evaluation/agriintel_current_hybrid_unjudged_annotation.csv` — only
  the 201 still-unjudged `D_current_hybrid_RRF` top-five passages; all emitted
  final-label cells are blank.
- `scripts/evaluation/run_agriintel_evaluation.py` — reproducible runner. Run
  `python scripts/evaluation/run_agriintel_evaluation.py --trials 3`.
  After reviewing generated outputs, reruns that replace metrics/results
  require `--overwrite-results`.
- `scripts/evaluation/prepare_hybrid_annotation.py` — regenerates the
  D-only pending-label sheet from the preserved full annotation and query
  results. It refuses to overwrite an existing reduced sheet.

Validation completed:

- `python -m pytest tests/test_prepare_hybrid_annotation.py tests/test_agriintel_evaluation.py -q`: **5 passed**.
- Advisory safety regressions: **16 passed, 72 deselected**. This selection
  covered the five supported crops' no-safe response, unsupported crop
  rejection, partial evidence, groundnut disease-cause handling, and chemical
  dose safeguards. One upstream AnyIO deprecation warning was emitted.
- The evaluation script produced 50 × 5 query/configuration rows, 604
  annotation rows, 19 preserved human final labels, and 585 pending labels.
  All five configurations had stable rankings across their 50 queries.
- The Chroma collection was read only. No human labels were generated by the
  script and no prior source review or result artifacts were replaced.

## Exact work remaining

1. For the primary D-only run, reviewers should complete the **201 blank**
   `final_relevance_label` cells in
   `data/evaluation/agriintel_current_hybrid_unjudged_annotation.csv`, using
   only 0/1/2. Then combine those adjudicated labels with the three already
   finalized D matches and calculate MRR@5 and Precision@5. Do not claim
   corpus-wide Recall@5 from the D-only pool; obtain a separate relevant-passage
   ground-truth set or label the metric explicitly as pool-relative.
2. Keep the **585 outstanding labels** in
   `data/evaluation/agriintel_annotation_sheet.csv` as the separate
   five-configuration ablation task. Do not merge the two annotation tasks.
3. Before measuring real generation quality, configure and verify a valid
   provider without exposing credentials, and prepare human-validated
   reference answers. The current mock path cannot provide LLM faithfulness,
   cosine similarity, or generation latency.
4. Verify CottonBot's supplied numerical values, exact metric methodology,
   and experimental contexts directly in the article. Its full text was not
   independently accessible during this run.

## Presentation outline

1. **Comparable quality metrics:** show the executive comparison table. Lead
   with “AgriIntel retrieval quality: not yet evaluated”; do not place latency
   beside quality metrics as a proxy.
2. **Balanced benchmark and label status:** show a sanitized view of the
   annotation sheet or JSON summary: 50 queries, 10 per crop, 604 pooled pairs,
   19 finalized, 585 pending. Keep farmer/query text private if not approved
   for display.
3. **Runtime performance only:** show the five-configuration latency table
   and label values “local latency, ms”; separately show the mock pipeline
   timing with a prominent “not LLM generation” note.
4. **Per-crop safety behavior:** show an application response for a
   supported evidence-backed query and a no-safe/limited-evidence response.
   Label counts as offline benchmark behavior, not agronomic validation.
5. **Paper figures:** if the publisher tables are verified before the talk,
   show the supplied Table 3/Table 4 transcriptions with citation and
   methodology context. If not, omit numerical claims from slides or label
   them explicitly as unverified task-brief transcriptions.
