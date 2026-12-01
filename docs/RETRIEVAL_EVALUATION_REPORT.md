# Retrieval Evaluation Report

Date: 2026-11-15

## Dataset and protocol

The reproducible benchmark is
`data/evaluation/retrieval_benchmark.json`. It contains 50 queries, ten for each
supported crop, spanning crop management intents and growth stages. The annotation
status is `awaiting_human_annotation`; no retrieved chunk has been declared ground
truth by the system.

The evaluator is `scripts/evaluate_retrieval.py`. It uses the same corpus and top-5
setting for four configurations:

| Configuration | Retrieval behavior |
|---|---|
| A — baseline | Existing semantic Chroma retrieval and rank order |
| B — crop-aware | Semantic retrieval with crop filter and safe unfiltered fallback |
| C — crop + intent + stage | B plus intent prioritization and observed-stage prioritization |
| D — full proposed | C plus duplicate/evidence checks and optional cross-encoder reranking |

Run:

```powershell
python scripts/evaluate_retrieval.py
```

To run the full configuration while skipping model loading:

```powershell
python scripts/evaluate_retrieval.py --disable-reranker
```

Without `--disable-reranker`, configuration D requests the cross-encoder. If the
model cannot load or score candidates, retrieval continues in its pre-rerank order
and records `unavailable` or `failed` status.

The command writes `data/evaluation/retrieval_results.json` and
`data/evaluation/retrieval_results.csv`. It records query, configuration, chunk IDs,
text, source/page, raw distance, derived similarity, reranker score, latency, and
insufficient-evidence status.

## Current measured status

The evaluator was run against the current persistent ChromaDB collection:

| Measure | Status |
|---|---|
| Queries executed | 50 |
| Configurations | 4 |
| Precision@5 | Awaiting reviewed labels |
| Recall@5 | Awaiting reviewed labels |
| MRR | Awaiting reviewed labels |
| Hit Rate@5 | Awaiting reviewed labels |
| Latency | Recorded per query/configuration |
| Insufficient evidence count | Recorded per configuration |

Final execution evidence from the current corpus:

| Configuration | Queries executed | Insufficient-evidence queries | Mean latency (ms) |
|---|---:|---:|---:|
| A — baseline | 50 | 0 | 150.945 |
| B — crop-aware | 50 | 0 | 47.081 |
| C — crop + intent + stage | 50 | 2 | 50.630 |
| D — full proposed | 50 | 2 | 1102.342 |

Configuration D reported `active` reranking for all 50 queries and assigned
cross-encoder scores to 231 returned passages. These are execution diagnostics,
not accuracy results.

The output deliberately does not report fabricated retrieval accuracy. Populate
`relevant_chunk_ids` and reviewed `relevance_labels` using
`docs/RETRIEVAL_BENCHMARK_ANNOTATION_GUIDE.md`, then rerun the evaluator to measure
the four metrics overall and per crop.

## External CottonBot comparison

The project brief records the following published CottonBot retrieval values:

| System | MRR | Recall@5 | Precision@5 |
|---|---:|---:|---:|
| CottonBot (published) | 0.8855 | 0.9476 | 0.9285 |
| AgriIntel baseline | Not measured | Not measured | Not measured |
| AgriIntel proposed | Not measured | Not measured | Not measured |

The CottonBot values are external literature results, not a run of this repository.
They are not directly comparable because the systems differ in crop coverage,
corpus, chunking, query distribution, relevance annotations, embedding/retrieval
configuration, and experimental conditions. This report therefore makes no
outperformance claim. Any future comparison must show matched corpus, queries,
labels, top-k, and scoring definitions.

## Limitations and next steps

1. Human reviewers must verify chunk IDs against the current persistent corpus.
2. A second reviewer should independently label a sample and resolve disagreements.
3. Reranker results should be reported separately when the model is unavailable;
   configuration D must not be described as active reranking in that case.
4. Answer correctness and citation faithfulness require a separate manually
   reviewed reference set and must not be inferred from retrieval metrics.
