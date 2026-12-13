# CottonBot vs AgriIntel AI - December 3 Presentation Comparison

**Status key:** Implemented = active in the checked-out AgriIntel runtime; Configured/inactive = code or setting exists but is not active; Experimental = measured only in the stated offline benchmark; Future = not implemented. CottonBot facts describe the cited paper; its full text and numerical tables were not independently accessible in this evaluation run.

## Executive framing

CottonBot is a cotton-focused LLM-RAG and agentic farming/irrigation assistant developed for Georgia, USA. AgriIntel AI is an implemented multi-crop advisory prototype for five crops, using an Indian agricultural-document collection, crop-aware evidence retrieval, weather context and interaction logging. The systems address related but distinct settings. No matched-corpus, matched-query, matched-judgment comparison has been run, so no superiority claim is supported.

| Dimension | CottonBot (published-paper description) | AgriIntel AI (verified current state) |
|---|---|---|
| Research objective / users | Cotton farming assistance and irrigation advice with LLM-RAG and agentic tools, for cotton growers/farm decision-makers in Georgia. | Retrieve crop-specific evidence and provide qualified advice for five crops. Farmer/advisory users are intended; no user study was run. |
| Geography / crop coverage | Cotton; Georgia-specific context and production guidance. | Rice, cotton, maize, groundnut and soybean; India-oriented institutional sources, but no region-stratified relevance evaluation. |
| Knowledge sources | Paper describes a Georgia cotton production guide and farm/weather context; corpus inventory and preprocessing are not verified here. | Nine registered PDFs (415 pages); live persistent Chroma collection has 1,483 vectors. A scanned one-page pink-bollworm leaflet remains OCR-pending and has no vectors. |
| Embedding / retrieval models | Paper reports six embeddings in its retrieval comparison, including all-MiniLM-L6-v2, Jina, E5, BGE and e5-mistral variants. | `sentence-transformers/all-MiniLM-L6-v2` on CPU for query and document embeddings. |
| Vector database / retrieval strategy | Paper compares Chroma and FAISS; exact candidate pooling/ranking methods are not independently verified. | Local ChromaDB `agri_knowledge`, cosine distance. Active enhanced path combines semantic Chroma search and local lexical/BM25-style scoring using RRF (`rrf_k=60`), with crop/intent/stage controls and evidence/diversity handling. |
| Reranking | Exact reranking implementation is not independently verified. | Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` is configured but disabled; it did not contribute to this run. |
| LLM / generation | Paper describes LLM-RAG and compares seven generation models; supplied figures are not independently verified here. | Effective provider is `mock`; current response synthesis is deterministic/rule-grounded, not an active generative LLM. Optional provider settings/code are inactive in this run. |
| Weather | Paper describes weather forecasts and farm-specific contextual inputs; details/provider not independently verified. | Open-Meteo geocoding/current conditions/three-day forecast are implemented when a location is provided. Weather was not called in the retrieval-quality benchmark. |
| Irrigation / sensors | Paper reports soil-moisture forecasting and sensor-based irrigation decisions. Supplied figures require paper verification. | Can retrieve irrigation guidance and use weather context. No soil-moisture sensor integration, LSTM predictor, sensor decision benchmark, autonomous valve control or CottonBot threshold is implemented. |
| Agentic functionality | Agentic tools are part of the stated paper design; exact tool autonomy/workflow not independently verified. | No autonomous agent/tool-planning loop is active. Current advisory flow is deterministic service orchestration with validation and abstention states. |
| Technology stack / interface | Exact stack/interface details are not verified from publisher full text in this run. | Python/FastAPI/Pydantic backend; React 19/Vite frontend; ChromaDB and SQLite persistence. |
| Dataset generation | Exact corpus size, annotation and train/test dataset generation are not established in this comparison. | Nine source PDFs / 415 pages underpin the live index; 1,483 vectors. SQLite stores farmer-interaction records and supports export. Interaction logs are not a validated training corpus or labeled evaluation ground truth. |
| Evaluation / available results | Supplied Table 3/4 and irrigation figures are transcribed from the brief; exact formulas, corpus, queries, labels, repetitions and sample sizes not confirmed. | Fixed 50-query benchmark, balanced 10 per crop. Current D hybrid RRF returned 204 passages (3 empty queries). 201 pending pairs got deterministic AI-assisted labels; 3 existing human labels are retained. Results are provisional only. |
| Research gap / actual contribution | CottonBot is a single-crop Georgia-specific system; not a matched baseline for an Indian multi-crop corpus. | Implemented multi-crop workflow combining crop/intent/stage-aware hybrid retrieval, source/page provenance, evidence-qualified response states, optional weather, safety checks and structured interaction logging. This is a scope/integration contribution, not a demonstrated quality advantage. |

## Supplied CottonBot paper figures - provenance caveat

Kandamali et al., "CottonBot: An AI-driven cotton farming assistant and irrigation advisor using LLM-RAG and agentic AI tools," *Smart Agricultural Technology* 12 (2025), 101640, DOI [10.1016/j.atech.2025.101640](https://doi.org/10.1016/j.atech.2025.101640). The publisher full text/tables could not be independently accessed for this run. The figures below reproduce the provided task-brief values only; verify them before presentation.

| Supplied CottonBot retrieval value | MRR | Recall@5 | Precision@5 |
|---|---:|---:|---:|
| all-MiniLM-L6-v2 + FAISS | 0.8855 | 0.9476 | 0.9285 |
| all-MiniLM-L6-v2 + Chroma | 0.8715 | 0.9375 | 0.9175 |

| Supplied CottonBot generation value | Faithfulness | Cosine similarity | Average generation time |
|---|---:|---:|---:|
| Llama 3.1 8B | 0.9681 | 0.9523 | 6.2 s |

| Supplied CottonBot irrigation claims | AgriIntel equivalent |
|---|---|
| Up to 98% R-squared for hybrid LSTM soil-moisture prediction; one-day-ahead MAE below 1.0 versus 1.4 manual; 100% decision agreement in the stated test; 45 kPa threshold and a 0.75-inch example. | Not implemented or measured. No comparable sensors, predictor, agreement study, units/sample details or field trial. These figures are not AgriIntel results. |

## Presentation guidance

Lead with different scope and implementation status. Put provisional AgriIntel retrieval metrics in a separately labeled panel. Do not compare them to CottonBot scores as if experimental conditions matched, or compare AgriIntel retrieval latency to CottonBot LLM generation latency. Present CottonBot figures as unverified article transcriptions unless checked against the publisher paper.
