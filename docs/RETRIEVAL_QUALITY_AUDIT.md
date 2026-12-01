# Retrieval Quality Audit

Date: 2026-11-15

## Scope and method

This audit traced the current path from PDF ingestion through query understanding,
ChromaDB retrieval, advisory generation, and interaction logging. The review covered
`app/rag/`, `app/services/`, `app/api/`, `app/core/`, `scripts/`, `tests/`,
`data/evaluation/`, and the frontend/dependency manifests. Existing tests were run
before implementation changes.

Baseline validation:

```text
pytest -q
80 passed, 1 warning, 167.88s
```

The persistent inventory reports 1,205 stored chunks across eight indexable PDFs,
with one scanned cotton leaflet marked as pending OCR. The repository also contains
untracked baseline and ChromaDB analysis artifacts; they were not modified.

## Existing implementation

### End-to-end execution path

1. `POST /advisory` in `app/api/advisory.py` calls
   `QueryUnderstandingService.extract_context`.
2. Crop, intent, and stage are extracted deterministically from keyword patterns in
   `app/services/query_service.py`.
3. `RetrievalService.retrieve` embeds the query with the singleton
   `EmbeddingService`, queries the global `ChromaVectorStore`, adds a regional scope,
   applies intent-specific rules, sorts, and returns the requested `top_k`.
4. Weather is fetched independently from Open-Meteo.
5. `LLMService.generate_advisory` applies a second evidence filter, builds a
   grounded prompt, calls the configured provider, or uses deterministic synthesis.
6. `dataset_service.log_interaction` stores the advisory, grounding flag, and
   source citations in SQLite.
7. `POST /retrieve` exposes the retrieval service directly without exposing
   retrieval diagnostics such as the raw distance, retrieval configuration, or
   candidate count.

### Chunking and provenance

`app/rag/chunker.py` cleans text, preserves page boundaries, targets 1,000
characters with 100-character overlap, and splits paragraphs/sentences. It rejects
short pages and optionally rejects chunks mentioning another supported crop without
mentioning the target crop.

`app/services/ingestion_service.py` extracts PDFs page by page with PyMuPDF,
normalizes a small set of glyphs, attaches crop/source/title/institution/year/topic,
and creates deterministic IDs from source, page, chunk index, and an MD5 text prefix.
`app/rag/metadata.py` validates only the current provenance fields:

```text
crop, source, title, institution, page, year, topic, chunk_index
```

Intent and growth-stage metadata are not generated or stored. The query's detected
intent and stage therefore cannot be matched against authoritative chunk metadata.
The source registry supplies document-level topics, but not passage-level labels.

### Embeddings and ChromaDB

`app/services/embedding_service.py` uses normalized
`sentence-transformers/all-MiniLM-L6-v2` embeddings and lazy-loads one model.
`app/rag/vector_store.py` stores a persistent cosine collection and queries it with
optional exact `{"crop": normalized_crop}` metadata filtering.

The vector store converts Chroma's returned cosine distance to
`max(0, 1 - distance)`. This is a useful monotonic similarity display, but it is
not a probability or percentage and is not calibrated relevance. Negative
similarities are clipped to zero, losing information. The API returns this derived
value as `score` and does not preserve the original distance.

### Retrieval and filtering

`RetrievalService.retrieve` requests at least 10 candidates, or 20 for disease
queries, then:

- strictly passes the crop to Chroma when a supported crop is known;
- filters candidates using text/topic keyword rules for intent;
- requires named pest/disease terms for some queries;
- optionally prefers location-compatible passages;
- applies custom lexical relevance bonuses for pest and disease queries;
- returns only the final `top_k`.

This is not a configurable baseline-versus-improved pipeline. The current service
always applies intent filtering and custom sorting when the caller provides intent,
and there is no explicit fallback to an unfiltered search when the filtered set is
empty or too small.

### Generation and citations

`LLMService.build_grounded_prompt` includes retrieved chunks, source, page, crop,
regional scope, and weather. It prohibits invented doses and asks the provider to
state when evidence is insufficient. `generate_advisory` filters evidence again,
creates `SourceReference` objects from the surviving chunks, and marks the answer
grounded only when evidence passes those checks.

The deterministic fallback summarizes the first three sentences of up to three
chunks. It also emits a weather-based instruction to postpone spraying when
precipitation exceeds 2 mm. That instruction is not required to be supported by a
retrieved agricultural passage, so weather can become a recommendation rather than
the explicitly bounded additional context requested by the project.

## Findings

### High-impact retrieval issues

1. **Strict crop filtering can produce false empty results.** A crop is an exact
   Chroma metadata filter. General agricultural passages, imperfectly tagged
   documents, and missing crop metadata are excluded before the service can assess
   their content. There is no safe fallback search.
2. **Intent filtering is brittle and over-restrictive.** Required terms are
   hard-coded in text and topic strings. A passage can be agriculturally relevant
   without using one of those exact terms, while a table of contents or generic
   passage can pass because its topic metadata contains a keyword.
3. **Growth stage is extracted but not used in retrieval.** `crop_stage` reaches
   the LLM prompt, but `RetrievalService.retrieve` has no stage parameter and no
   stage-aware ranking/filtering.
4. **No cross-encoder reranking exists.** Candidate selection ends after Chroma
   similarity, lexical filtering, and custom sorting. The proposed
   `cross-encoder/ms-marco-MiniLM-L-6-v2` is not present in the dependency or
   configuration surface.
5. **No duplicate or near-duplicate suppression exists.** Overlapping chunks and
   repeated PDF/table content can consume multiple final slots. The chunk ID
   includes text but retrieval does not deduplicate by normalized text, source/page,
   or similarity.
6. **Evidence quality is not represented as retrieval diagnostics.** Empty text,
   missing source/page, contradictory passages, original distance, fallback use,
   and insufficient candidate counts are not returned or logged.
7. **The current score is easy to misinterpret.** It is a clipped transform of
   cosine distance, not a probability. It should be named/documented as similarity
   and the raw distance should be retained for experiments.
8. **Filtering and generation have separate relevance rules.** A chunk can survive
   retrieval but be rejected by the larger `_has_relevant_evidence` implementation,
   making behavior difficult to evaluate and causing valid complementary evidence
   to disappear.
9. **The build script is destructive.** `scripts/build_knowledge_base.py` calls
   `vector_store.clear()` before ingestion. This conflicts with the project
   requirement not to delete or overwrite existing ChromaDB data without explicit
   approval and makes reproducibility/data recovery riskier.

### Evaluation issues

1. `data/evaluation/benchmark_queries.json` contains 20 queries, four per crop,
   rather than the requested minimum of 50 and ten per crop.
2. Entries use `id` and `category`, not the requested `query_id`, `intent`, and
   `growth_stage` fields.
3. `scripts/test_retrieval.py` measures substring topic hits and crop metadata
   fidelity. It does not use manually verified relevant chunk IDs, so it cannot
   calculate valid Precision@5, Recall@5, MRR, or Hit Rate@5.
4. No relevance labels are present. Expected topics and expected filenames are
   hypotheses, not verified ground truth.
5. There is no configuration comparison, latency measurement, insufficient-evidence
   count, per-crop report, CSV output, or external-literature comparison.
6. The published CottonBot values are not currently represented in a controlled
   comparison artifact. Any future comparison must label them as external results
   from a different corpus and protocol.

## Proposed modifications

Changes should be incremental and preserve the current ChromaDB/frontend/API
architecture:

1. Add an explicit retrieval configuration/options object. Preserve a baseline mode
   that performs the current semantic Chroma search and records raw distance,
   derived similarity, IDs, text, metadata, and latency.
2. Add crop, intent, and stage as prioritization signals rather than unconditional
   rejection. Use a staged fallback: exact metadata filter, relaxed crop search,
   then unfiltered semantic candidates when evidence is insufficient.
3. Add optional stage-aware lexical/metadata scoring using only stages observed in
   the knowledge base; do not invent unsupported stages.
4. Add an optional lazy cross-encoder reranker with explicit availability status and
   a baseline fallback when model loading/download fails. Keep the dependency/config
   optional and test with a fake reranker.
5. Deduplicate normalized exact/near-identical passages while retaining
   complementary passages and provenance.
6. Preserve source/page and raw retrieval diagnostics in an internal result model;
   expose only backward-compatible API fields unless a deliberate schema extension
   is needed.
7. Make evidence insufficiency explicit and pass only selected evidence to the LLM.
   Treat weather as context, not proof; disclose conflicts and missing support.
8. Replace the heuristic benchmark with a 50-query, five-crop structure and an
   annotation guide. Leave relevant chunk IDs/labels empty until human review.
9. Implement a metric script for the four configurations and generate JSON/CSV
   results plus a report that distinguishes measured internal results from
   CottonBot's external published values.
10. Change knowledge-base building to an explicit opt-in reset or additive/upsert
    mode so existing ChromaDB data is not deleted by the normal build command.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| An exact crop filter excludes useful general passages | Use a candidate fallback and mark crop confidence/metadata match |
| Lexical intent/stage signals remove complementary evidence | Prioritize and score signals; do not require every signal in one chunk |
| Cross-encoder download is unavailable | Lazy optional loading, explicit status, baseline fallback, and tests |
| Reranker changes score ordering unexpectedly | Keep baseline mode, record candidates/scores, and compare on fixed labels |
| Existing Chroma IDs/data drift | Never clear the persistent collection during evaluation; use snapshots only with approval |
| Unsupported advice appears more complete | Require evidence support and preserve an insufficient-evidence response |
| Benchmark labels are fabricated | Keep labels empty until human annotation and report unmeasured metrics honestly |

## Expected evaluation methodology

Use the same indexed corpus, query set, top-k, and manually verified relevant
chunk IDs for all configurations:

- A: baseline semantic Chroma retrieval;
- B: semantic retrieval plus crop prioritization/fallback;
- C: B plus intent and observed growth-stage prioritization;
- D: C plus optional cross-encoder reranking and evidence-quality checks.

For each query, record retrieved IDs, text, source/page, raw distance, similarity,
latency, configuration, and insufficient-evidence status. Once labels exist,
calculate Precision@5, Recall@5, MRR, and Hit Rate@5 using the labeled relevant
chunk IDs. Report overall and per-crop results, and keep answer-generation
evaluation separate from retrieval metrics.

## Audit conclusion

The current system has a sound backward-compatible foundation: page-preserving
ingestion, deterministic chunk IDs, persistent ChromaDB, crop extraction,
provenance-aware schemas, and a passing 80-test baseline. The primary quality
problem is not the absence of a vector store; it is the combination of strict,
non-fallback filters, unused stage information, no reranking/deduplication, and an
evaluation script without verified relevance labels. The next implementation phase
should address those issues without rebuilding the corpus or replacing ChromaDB.
