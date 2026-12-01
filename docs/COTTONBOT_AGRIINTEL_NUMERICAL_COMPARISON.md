# CottonBot and AgriIntel AI: Technical and Numerical Comparison

Prepared for the December 3 project presentation.

## Evidence and provenance

- **AgriIntel implementation facts** below were checked against the current
  repository, runtime settings, the live local Chroma collection, and the
  evaluation artifacts named in this document.
- The CottonBot citation and publication metadata were resolved from the
  [DOI](https://doi.org/10.1016/j.atech.2025.101640) and cross-checked against
  [OpenAlex metadata](https://api.openalex.org/works/W4416451653):
  Kandamali et al., “CottonBot: An AI-driven cotton farming assistant and
  irrigation advisor using LLM-RAG and agentic AI tools,” *Smart Agricultural
  Technology*, 12 (2025), article 101640.
- The DOI resolves to Elsevier article PII `S2772375525008718`, but the
  publisher page returned an access error in this run. The numerical Table 3,
  Table 4, and irrigation values below reproduce the figures supplied in the
  task brief; they **could not be independently checked against the article's
  tables, text, or figures**. Verify them in the published article before
  presenting them as independently validated paper results.
- No AgriIntel accuracy, retrieval-quality, faithfulness, or agronomic
  effectiveness result is inferred from configuration, code, latency, or tests.

## At-a-glance comparison

| Area | CottonBot paper | AgriIntel AI: verified current state |
|---|---|---|
| Scope | Cotton farming assistant and irrigation advisor. | Five configured crops: rice, cotton, maize, groundnut, soybean. |
| Runtime generation | Paper describes local/open-weight LLM and agentic tooling; generation models are compared in Table 4 below (figures supplied in task brief; primary table not independently accessible here). | Effective `llm_provider` is `mock`. The response path uses deterministic rule-grounded synthesis; no generative LLM is called in the current runtime configuration. |
| Other model settings | The supplied Table 4 compares seven LLMs. | Unused configuration defaults include Gemini `gemini-1.5-flash`, OpenAI `gpt-4o-mini`, and Groq `llama-3.1-8b-instant`. They are not active with `mock`. Ollama is mentioned in a settings comment but has no provider call path. |
| Embeddings / vector store | Paper compares six embedding models over Chroma and FAISS in Table 3. | `sentence-transformers/all-MiniLM-L6-v2`; persistent local Chroma collection `agri_knowledge`, cosine distance. |
| Retrieval | Paper reports the Chroma/FAISS retrieval comparison in Table 3. | Semantic Chroma search and a local BM25-style lexical scorer are fused by reciprocal-rank fusion (RRF); crop, intent, stage, applicability, and diversity filters/ranking follow. The optional cross-encoder reranker is configured **off**. |
| Weather / irrigation | Paper reports sensor-based soil-moisture forecasting and irrigation decisions; values supplied below. | Open-Meteo current weather and a three-day forecast provide contextual input. No physical soil-moisture sensor, LSTM forecast, autonomous valve control, or CottonBot irrigation threshold is implemented. |
| Quality evidence | Numerical paper results are listed below with the provenance caveat above. | Retrieval benchmark: 50 queries × 4 configurations, zero labeled queries per configuration, and null quality metrics. Recorded values are latency only. |

## AgriIntel implementation details

| Component | Verified implementation |
|---|---|
| Backend | Python, FastAPI, Pydantic; PDF extraction uses PyMuPDF. |
| Frontend | React 19 JavaScript application built with Vite; Oxlint is the configured lint command. |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, lazily loaded and used for query and document embeddings. |
| Vector database | Persistent local ChromaDB, collection `agri_knowledge`, cosine metric. |
| Retrieval active by default | Semantic retrieval + lexical term scoring + RRF (`rrf_k=60`), crop-context and intent filters, optional stage and regional ranking. Default final `top_k=4`. |
| Reranking | Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` is configured, but `reranker_enabled=false`; it is not active in the current runtime. |
| Weather | Open-Meteo geocoding and forecast APIs. Returned context can include location/coordinates, current temperature, relative humidity, precipitation, wind speed, condition, and a three-day summary of precipitation and min/max temperatures. |
| Persistence | SQLite table `farmer_interactions`; schema and fields are listed below. |

### Five-crop knowledge-base inventory

The source inventory lists nine PDFs. The live collection contains 1,483 indexed
vectors. The current-code re-extraction dry run produced 3,909 candidate chunks;
those candidates are **not** the live index and must not be reported as indexed
counts. The difference is an unresolved index/source rechunking discrepancy;
the collection was not rebuilt.

| Crop | Source PDFs / pages | Live Chroma vectors | Current-code re-extraction candidates (dry run only) |
|---|---:|---:|---:|
| Rice | 1 / 101 | 313 | 1,056 |
| Cotton | 3 / 54 | 164 | 558 |
| Maize | 1 / 81 | 261 | 889 |
| Groundnut | 3 / 145 | 638 | 1,023 |
| Soybean | 1 / 34 | 107 | 383 |
| **Total** | **9 / 415** | **1,483** | **3,909** |

The live collection's source breakdown is:

- Rice: `rice_production_and_protection.pdf` — 313.
- Cotton: `cotton_production_and_protection.pdf` — 151; `cotton_cicr_technologies.pdf` — 13.
- Maize: `maize_production_and_protection.pdf` — 261.
- Groundnut: `groundnut_production_guide.pdf` — 381; `groundnut_production_technologies_iigr.pdf` — 203; `groundnut_protection_technologies_iigr.pdf` — 54.
- Soybean: `soybean_management_advisory.pdf` — 107.

The cotton pink-bollworm leaflet is the third registered/source PDF but has no
indexed vectors: it is a one-page scanned image and its OCR status is pending.
Every live vector had nonempty source, crop, page, year, and topic metadata in
the read-only audit. The ingestion defaults are 300 characters per chunk and
50-character overlap; the current live counts do not match a fresh run of that
configuration.

### Advisory response and interaction dataset

The API extracts crop, intent, and growth stage; retrieves evidence; requests
Open-Meteo context when a location is supplied; validates evidence and chemical
details; generates a grounded advisory; and logs the result.

The advisory response includes: `interaction_id`, `timestamp`, `query`, `crop`,
`location`, `intent`, `intents`, `supported_intents`, `unsupported_intents`,
`evidence_status`, `advisory_state`, `crop_stage`, `weather`, `advisory`,
`sources`, and `evidence_grounded`.

SQLite table `farmer_interactions` stores `interaction_id`, `timestamp`, `query`,
`crop`, `location`, `intent`, `crop_stage`, `weather_summary`, `advisory`,
`evidence_grounded`, `source_count`, `raw_sources_json`, and `created_at`.
Weather is persisted as a compact summary string when available, not as the
complete returned weather object. Sources are serialized as JSON references.

## CottonBot retrieval metrics — Table 3

The following values and table labels were supplied in the task brief and are
transcribed without rounding. Metrics are unitless. Context beyond the stated
embedding/vector-store comparison could not be verified against the publisher
article in this run.

| Embedding | Chroma MRR | Chroma Recall@5 | Chroma Precision@5 | FAISS MRR | FAISS Recall@5 | FAISS Precision@5 |
|---|---:|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | 0.8715 | 0.9375 | 0.9175 | 0.8855 | 0.9476 | 0.9285 |
| jina-embeddings-v2-base-en | 0.8252 | 0.9052 | 0.9015 | 0.8332 | 0.9114 | 0.9193 |
| intfloat/e5-base | 0.8125 | 0.8945 | 0.8845 | 0.8225 | 0.9045 | 0.8963 |
| BAAI/bge-base-en-v1.5 | 0.8750 | 0.9045 | 0.9045 | 0.8805 | 0.9095 | 0.9110 |
| e5-mistral-7b-instruct | 0.8610 | 0.8715 | 0.8375 | 0.8716 | 0.8934 | 0.8645 |
| BAAI/bge-m3 | 0.8455 | 0.8700 | 0.8300 | 0.8653 | 0.8860 | 0.8605 |

**AgriIntel comparison:** Not yet evaluated for MRR, Recall@5, or Precision@5.
There are no complete query-level relevance labels for the 50-query benchmark.

## CottonBot generation metrics — Table 4

Values below are the task-brief transcription. Faithfulness and cosine
similarity are unitless; average generation time is seconds.

| LLM | Parameters | Faithfulness | Cosine similarity | Average generation time |
|---|---:|---:|---:|---:|
| Llama 3.1 | 8B | 0.9681 | 0.9523 | 6.2 s |
| Llama 3 | 8B | 0.9617 | 0.9517 | 6.2 s |
| Llama 2 | 7B | 0.8088 | 0.7983 | 4.5 s |
| Phi 3 | 3.8B | 0.8792 | 0.8492 | 2.3 s |
| Mistral | 7.2B | 0.8945 | 0.8977 | 5.3 s |
| DeepSeek-R1 | 7.6B | 0.9412 | 0.9388 | 6.4 s |
| Gemma 3 | 4.3B | 0.8529 | 0.8641 | 3.4 s |

**AgriIntel comparison:** Not yet evaluated for faithfulness or cosine
similarity. Its current default response path is deterministic rather than a
generative LLM. The latency values below are retrieval benchmark timings and
must not be compared to CottonBot generation time.

## CottonBot irrigation figures supplied in the brief

These are reported here as paper figures per the supplied task extract; the
publisher's underlying text and figure captions were not accessible for
independent verification in this run.

| Measure / example | CottonBot value supplied | AgriIntel status |
|---|---|---|
| Hybrid LSTM soil-moisture forecasting | Reported up to 98% R² (unitless). | No LSTM or physical soil-moisture sensor forecasting is implemented. |
| One-day-ahead soil-moisture prediction | MAE below 1.0 versus 1.4 for manual estimates. Units and exact test context were not independently verifiable. | Not evaluated; no equivalent sensor/forecast test. |
| One-day irrigation decision agreement | 100% for both CottonBot and manual decisions against sensor-based decisions in the reported test. | Not evaluated; no sensor-based decision-agreement study. |
| Cotton irrigation threshold | 45 kPa. | Not implemented as a CottonBot threshold. |
| Example recommendation | Weighted root-zone tension 52.3 kPa; no forecast rainfall; apply 0.75 inches within 24 hours. | Not an AgriIntel output or result. |

## AgriIntel evaluation: what is and is not measured

The current `data/evaluation/retrieval_results.json` reports 50 queries across
four configurations. All four have zero labeled queries and `metrics: null`.
Therefore, retrieval quality is **Not yet evaluated**; latency is the only
reported numerical result here.

| Configuration | Queries | Labeled queries | Mean latency (ms; latency only) | Insufficient-evidence count | Quality metrics |
|---|---:|---:|---:|---:|---|
| A_baseline | 50 | 0 | 159.83434 | 0 | null |
| B_crop_aware | 50 | 0 | 161.18974 | 0 | null |
| C_crop_intent_stage | 50 | 0 | 131.29042 | 2 | null |
| D_full_proposed | 50 | 0 | 1319.7821 | 2 | null |

The counts above are run measurements, not precision, recall, MRR, or accuracy.
The benchmark has no frozen complete ground truth. The human-review CSV has 125
candidate pairs: 19 finalized labels (12 label-0, 3 label-1, 4 label-2) and 106
blank final labels. The 240-row working annotations include heuristic labels
and are not complete verified ground truth. No comparison or superiority claim
is justified by these artifacts.

## Implemented versus incomplete or unverified

| Feature | Status |
|---|---|
| Five-crop PDF corpus, extraction, embeddings, Chroma indexing | Implemented; live vectors and metadata audited. Current index versus re-extraction count discrepancy remains unresolved. |
| Hybrid semantic + lexical retrieval and RRF | Implemented and active in enhanced runtime mode. |
| Cross-encoder reranking | Implemented as optional, but disabled by current setting. |
| Weather context | Implemented via Open-Meteo; availability depends on location and network/API response. |
| Evidence citations and chemical-dose safeguards | Implemented in code and regression tested; not agronomically validated. |
| Safe evidence-gap states and out-of-scope crop handling | Implemented and regression tested; see [CROP_RETRIEVAL_FAILURE_AND_SAFE_FALLBACK.md](./CROP_RETRIEVAL_FAILURE_AND_SAFE_FALLBACK.md). |
| Live generative LLM | Optional provider code exists, but not active with current `mock` setting. |
| CottonBot's soil sensor / LSTM / agentic irrigation control | Not implemented. |
| Retrieval/generation quality metrics for AgriIntel | Not yet evaluated; labels are insufficient. |
| Field outcomes, yield, water savings, farmer adoption, agronomic validity | Not evaluated. |

## Suggested presentation outline and screenshots

1. **System scope and architecture:** show the five crop selectors and the
   semantic + lexical + RRF pipeline. Screenshot: frontend crop selector and
   query form; avoid showing credentials or local environment details.
2. **Knowledge base:** present the inventory table and call out the 1,483 live
   vectors versus 3,909 dry-run candidates. Screenshot: knowledge-base status
   panel plus a cited source passage; label counts as live versus dry-run.
3. **Advisory safety:** demonstrate evidence-supported, limited-evidence, and
   no-safe-recommendation states. Screenshot: Groundnut page-25 citation and a
   separate no-evidence response with the precaution and KVK guidance.
4. **Evaluation honesty:** show the four latency-only values, zero labels, null
   quality metrics, and human annotation completion. Screenshot: a sanitized
   evaluation table/JSON view.
5. **CottonBot paper figures:** present Tables 3 and 4 and the irrigation
   figures only after checking them against the published article. Label every
   paper metric with its experimental context; do not compare unrelated
   AgriIntel latencies or imply AgriIntel superiority.

## Repository evidence

- Runtime and retrieval settings: `app/core/config.py`,
  `app/services/embedding_service.py`, `app/services/retrieval_service.py`.
- Live corpus snapshot: `report_output/report-evidence/crop_knowledge_base_inventory.json`;
  current source registry: `data/knowledge_base/sources.json`.
- Evaluation: `data/evaluation/retrieval_results.json`,
  `data/evaluation/retrieval_benchmark.json`,
  `data/evaluation/pilot_results/pilot_annotation_human_review.csv`, and
  `docs/research/EXPERIMENTAL_EVALUATION_PLAN.md`.
