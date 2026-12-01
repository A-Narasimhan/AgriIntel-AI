# Publication-Readiness Assessment

**Assessment date:** 2026-11-29  
**Repository branch:** `integration/audit-consolidated`  
**Repository commit:** `b8583b366181c95cfa050832048cef6fbe28f43a`

This assessment distinguishes implemented behavior, focused automated tests, and experimentally validated publication claims. It does not treat passing unit tests as agronomic accuracy or publication-grade field evidence.

## Executive conclusion

Four contributions have identifiable implementation support:

1. A five-crop Indian knowledge-base implementation exists.
2. Semantic retrieval and lexical candidate retrieval are implemented, and reciprocal-rank fusion (RRF), stage/entity relevance ranking, deduplication and optional reranking are implemented.
3. Crop, intent, growth-stage and regional applicability validation is implemented.
4. Evidence-based abstention and partial-support responses are implemented.
5. SQLite interaction dataset generation is implemented and persisted in the checked-out database.

The implementation is **not yet publication-ready as an experimentally measured system**. The principal missing evidence is human ground truth for retrieval and an expert-reviewed advisory decision set for incorrect recommendations and correct abstentions.

No novelty claim should be made solely from RAG, weather integration or multi-crop coverage. A published-literature comparison would require an independent literature search; the supplied CottonBot paper can establish that at least one related cotton RAG system exists, but it is not enough to prove novelty.

## 1. Multi-crop Indian agricultural knowledge base

### Status

**Implemented, but regional and agronomic coverage is not fully validated.**

The current configuration defines five target crops: rice, cotton, maize, groundnut and soybean in `app/core/config.py:45-46`.

The source registry has nine entries and identifies ICAR/ICAR-institute publications in `data/knowledge_base/sources.json`. The checked-out PDF inventory contains:

| Crop | PDF files | PDF pages | Registry entries |
|---|---:|---:|---:|
| Rice | 1 | 101 | 1 |
| Cotton | 3 | 54 | 3 |
| Groundnut | 3 | 145 | 3 |
| Maize | 1 | 81 | 1 |
| Soybean | 1 | 34 | 1 |

The persistent ChromaDB collection `agri_knowledge` directly contained **1,483 vectors** at assessment time. Per-crop vector counts require a fresh metadata breakdown and should be recorded with the publication experiment.

One cotton source is explicitly marked as requiring OCR and pending OCR status in `sources.json`, so the cotton PBW leaflet should not be counted as text-indexed evidence merely because its PDF exists.

### Exact source files/functions

- `app/core/config.py`: supported-crop and storage configuration.
- `data/knowledge_base/sources.json`: source registry and institutional metadata.
- `app/rag/chunker.py`: page-preserving chunking and text cleaning.
- `app/rag/metadata.py`: crop normalization and metadata validation.
- `app/services/ingestion_service.py`: PDF ingestion and OCR guard.
- `app/rag/vector_store.py`: `sync_source_chunks`, `add_chunks`, `search`, `all_chunks`.
- `app/services/embedding_service.py`: embedding model integration.
- `scripts/build_knowledge_base.py`: knowledge-base build workflow.

### Existing tests

- `tests/test_chunker.py`: page preservation and crop filtering.
- `tests/test_ingestion_service.py`: OCR skip, PDF normalization and ingestion behavior.
- `tests/test_vector_store.py`: source synchronization and stale-ID removal.
- `tests/test_advisory_pipeline.py`: representative crop-category tests across all five crops.

Fresh test-suite result: **174 passed, 1 warning**.

### Available experimental results

The repository contains source counts and a benchmark structure, but no expert-reviewed statement that each crop is comprehensively covered. There is no reported metric for knowledge-source completeness or region coverage.

### Missing evidence

- Human verification of source authenticity and source-page applicability.
- Per-crop/per-topic indexed chunk counts.
- Coverage matrix by pest, disease, irrigation, cultivation, nutrient, weed and harvest intent.
- Regional applicability by state/district.
- Expert confirmation that scanned/OCR-pending documents are excluded or safely handled.

### Minimum experiments

1. Construct a crop/topic/region/intent coverage matrix from the final indexed chunk set.
2. Have agronomic reviewers verify source selection and page-level extraction.
3. Record a per-crop test set with sufficient examples of positive evidence and known insufficient evidence.
4. Report excluded and OCR-pending documents separately.

## 2. Hybrid semantic + lexical retrieval using RRF and additional ranking

### Status

**Implementation exists; publication-grade comparative evidence does not.**

The implementation uses ChromaDB cosine semantic search in `app/rag/vector_store.py:search` and a local TF-IDF-like lexical index in `app/services/retrieval_service.py:_lexical_search`.

RRF is implemented in `_fuse_ranked_candidates`:

- reciprocal rank formula: `1 / (rrf_k + rank)`;
- default `rrf_k` is `60`;
- semantic and lexical lists are fused by chunk ID;
- the union is sorted by fused score.

Additional ranking follows RRF/hybrid fusion and includes:

- crop metadata match;
- growth-stage term score;
- entity relevance;
- named disease/pest relevance;
- regional applicability;
- semantic or fusion score.

Optional cross-encoder reranking exists in `_rerank`, but the default configuration is disabled. Its configured model is only a setting and must not be described as active unless reranking is enabled and loading succeeds.

### Semantic-only, lexical-only and hybrid comparison

Semantic-only comparison is possible in existing infrastructure:

- `retrieval_service.retrieve(..., hybrid=False)` disables lexical candidates and returns semantic candidates.
- The existing evaluator's baseline and enhanced-without-hybrid configurations both use `hybrid=False`, though they differ in metadata and intent/stage controls.

Lexical-only comparison is **not exposed as a public retrieval mode**. `_lexical_search` is private and can be invoked directly in a controlled experiment, but the existing evaluator does not compare it.

The existing `scripts/evaluate_retrieval.py` configurations are:

- A baseline: unfiltered semantic retrieval;
- B crop-aware: semantic retrieval with crop filtering;
- C crop + intent + stage: semantic retrieval with controls;
- D full proposed: controls plus hybrid RRF plus optional reranking.

This does not isolate semantic-only versus lexical-only versus hybrid retrieval. The script conflates control features and fusion features.

Minimum design for a publication comparison:

1. Semantic-only: crop-filtered or unfiltered semantic search, fixed top-k, no lexical, no reranking.
2. Lexical-only: same index/corpus, fixed top-k, no reranking.
3. Hybrid RRF: semantic and lexical lists fused before existing validation/ranking.
4. Hybrid RRF + reranking: only if reranking is enabled and reproducible.
5. Keep corpus, queries, top-k and candidate filtering identical within the comparison.

### Exact source files/functions

- `app/rag/vector_store.py:search`
- `app/services/embedding_service.py`
- `app/services/retrieval_service.py:_lexical_search`
- `app/services/retrieval_service.py:_fuse_ranked_candidates`
- `app/services/retrieval_service.py:_stage_score`
- `app/services/retrieval_service.py:_rerank`
- `app/services/retrieval_service.py:retrieve`
- `scripts/evaluate_retrieval.py`

### Existing tests

- `tests/test_retrieval_service.py::test_hybrid_fuses_lexical_candidates_with_semantic_candidates`
- `tests/test_retrieval_service.py::test_rrf_keeps_the_union_available_for_later_filtering`
- `tests/test_retrieval_service.py::test_optional_reranker_sets_scores_without_downloading_model`
- `tests/test_retrieval_service.py::test_explicit_reranking_loads_when_setting_is_disabled`
- `tests/test_retrieval_service.py::test_enhanced_retrieval_deduplicates_repeated_passages`
- `tests/test_evaluate_retrieval.py` verifies evaluator controls and metric calculations.

These tests verify mechanics, not retrieval quality.

### Available experimental results

Existing result files contain latency and candidate lists, but no valid retrieval metrics:

- `data/evaluation/retrieval_results.json`: 50 queries, 4 configurations, `labeled_query_count=0`, metrics `null`.
- `data/evaluation/pilot_results/retrieval_results.json`: 25 queries, 4 configurations, `labeled_query_count=0`, metrics `null`.
- `data/evaluation/configured_results/retrieval_results.json`: check before citing; it may contain runtime candidate/latency artifacts, not measured quality.

The evaluator's mean latency values are not stable benchmark evidence because they include local machine, model-loading, reranker availability and runtime variance.

### Ground-truth annotation data

The 50-query benchmark in `data/evaluation/retrieval_benchmark.json` has:

- `annotation_status: awaiting_human_annotation`;
- empty `relevant_chunk_ids`;
- empty `relevance_labels`;
- empty `annotation_notes`.

Therefore, it is not ground truth and no metrics should be calculated from it.

The 25-query pilot in `data/evaluation/pilot_25_queries.json` has the same status and is not ground truth.

The 240-row `pilot_annotation_working.csv` contains label-like values:

- label 2: 116;
- label 1: 90;
- label 0: 34.

However, `docs/pilot_annotation_qc_summary.md` states these preliminary labels were completed automatically by a temporary similarity/heuristic script. It explicitly says no human reading-based relevance judgment was performed and that suggested labels are heuristics.

The 125-row human-review file contains only:

- 19 final labels populated: 12 zeros, 4 twos, 3 ones;
- 106 blank final labels;
- only one non-empty reviewer note.

It is therefore incomplete and not valid as the sole ground-truth test set.

### Pilot sufficiency

**Not sufficient for publication metrics.**

The pilot covers 25 queries, five queries per crop, and 240 candidate/query rows. It is useful for QC and for prioritizing review, but:

- it is query-starved for broad retrieval claims;
- only 19 of 125 review records have populated final labels;
- 106 of those records remain blank;
- the working label distribution was generated by heuristic/similarity logic;
- inter-annotator agreement is absent;
- the final benchmark fields were not populated;
- negative and abstention cases are not finalized in a single adjudicated dataset.

The 50-query benchmark is also too small for strong crop-wise conclusions unless every query/chunk label is independently reviewed and a much larger held-out set is added.

### Minimum experiments

1. Populate and freeze the 50-query benchmark with independent human relevance labels.
2. Resolve disagreements and calculate Cohen's kappa or percent agreement on a minimum 20-30% overlap set.
3. Verify each graded label 0/1/2 against the original source page.
4. Repeat all isolated retrieval configurations on the frozen test set.
5. Report per-query and macro/micro Precision@5, Recall@5, MRR and Hit Rate@5 with 95% confidence intervals or bootstrap intervals.
6. Report crop-wise and intent-wise results.
7. Add a hard-negative set for cross-crop passages, incompatible stages and regional conflicts.

## 3. Agronomic applicability validation across crop, region, growth stage and intent

### Status

**Substantially implemented and focused tests exist; expert endorsement and live field validation are absent.**

Crop applicability includes:

- deterministic crop extraction and normalization;
- explicit-query/crop conflict rejection in `app/api/advisory.py`;
- crop metadata filtering in `app/services/retrieval_service.py`;
- cross-crop passage safeguards in `app/rag/metadata.py` and `app/services/evidence_validation.py`.

Intent applicability includes keyword extraction in `app/services/query_service.py`, intent-aware retrieval and `_validated_evidence_sentences` checks in `app/services/llm_service.py`.

Growth-stage handling includes:

- stage extraction;
- stage term ranking;
- explicit stage-conflict filtering;
- dedicated stage tests.

Regional handling includes state/location mapping and scope checks. It also handles the Guntur/Gujarat South Saurashtra case, as tested. Regional inference is still a limited regex/state mapping rather than a comprehensive geographic knowledge system.

### Exact source files/functions

- `app/services/query_service.py`: `extract_context`, `extract_intents`, `extract_query_crop`.
- `app/api/advisory.py`: crop conflict validation and advisory pipeline.
- `app/services/retrieval_service.py`: `_matches_crop_context`, `_matches_any_intent`, `_regional_scope`, `_location_regions`, `retrieve`.
- `app/services/evidence_validation.py`: structure, stage and irrigation-action validation.
- `app/services/llm_service.py:_intent_evidence_by_applicability`
- `app/services/llm_service.py: intent_coverage`

### Existing tests

Existing focused tests include:

- stage-specific disease withholding;
- Guntur typo and Maharashtra/Indore region checks;
- groundnut irrigation location applicability;
- incompatible stage irrigation;
- crop metadata conflicting with named pest/disease;
- technology table and OCR-corrupted date rejection;
- combined multi-intent coverage.

Representative test names are in `tests/test_advisory_pipeline.py` and `tests/test_retrieval_service.py`.

### Available experimental results

There are pass/fail unit tests, but no measured false-accept, false-reject, region-accuracy or stage-accuracy rates.

### Missing evidence

- an expert-labeled applicability test set;
- geographic coverage beyond the currently implemented locations;
- systematic stage coverage across all five crops;
- named pest/disease terminology coverage;
- false-positive and false-negative rates for crop/region/stage/intent validation;
- field or agronomist review of outputs.

### Minimum experiments

Create stratified test sets containing:

- correct crop, region and stage;
- wrong crop metadata;
- wrong regional scope;
- wrong explicit stage;
- wrong named disease/pest;
- two simultaneous intents;
- unsupported named pest/disease;
- broad general query requiring clarification.

Measure per dimension:

- applicability precision;
- applicability recall;
- macro accuracy;
- abstention precision/recall;
- false recommendation rate;
- false abstention rate.

Have two agronomists label the final advisory, not only the retrieved chunk.

## 4. Evidence-based abstention for insufficient or contextually inappropriate evidence

### Status

**Implemented through deterministic coverage and sanitization; experimental abstention performance is absent.**

`LLMService.generate_advisory`:

- requests evidence for every detected intent;
- refuses broad named-pest queries unless a specific pest term is present;
- rejects missing regional applicability;
- withholds incomplete or unsupported chemical recommendations;
- returns an abstention when no validated chunk remains;
- adds explicit caveats when only some intents are supported.

`AdvisoryResponse` reports `supported`, `partial`, or `insufficient` and a boolean `evidence_grounded`.

### Exact source files/functions

- `app/services/llm_service.py:generate_advisory`
- `app/services/llm_service.py:_intent_evidence_by_applicability`
- `app/services/llm_service.py:intent_coverage`
- `app/services/llm_service.py:_sanitize_chemical_doses`
- `app/services/evidence_validation.py`
- `app/api/advisory.py: generate_advisory`
- `app/core/schemas.py:AdvisoryResponse`

### Existing tests

- incomplete pesticide dose withholding;
- complete dose retention;
- stage-conflict withholding;
- regional-scope withholding;
- named-disease evidence requirements;
- combined symptom-and-management requirements;
- missing-intent coverage;
- Guntur/Gujarat partial-support response.

The Guntur test demonstrates a partial-support outcome: the Tikka evidence remains supported, while Gujarat irrigation evidence is excluded and the overall advisory is not grounded.

### Available experimental results

Pass/fail test outcomes verify selected cases. They do not measure false recommendations or correct abstentions over a representative set.

### Missing evidence

- confusion matrix for recommendation versus abstention;
- expert-reviewed unsafe recommendation set;
- false-positive recommendation rate;
- false abstention rate;
- regional and stage-negative test set;
- provider-independent evaluation of mock and external-provider output.

### How to measure incorrect recommendations and correct abstentions

For every test case, store:

- query;
- crop;
- location;
- stage;
- detected intents;
- expert ground-truth label: recommend, recommend-with-caveat, or abstain;
- retrieved source IDs/pages;
- actual evidence_status;
- actual evidence_grounded;
- expert judgment: correct, incorrect but safe, incorrect/unsafe.

Minimum binary metrics:

- abstention precision = correct abstentions / all abstentions;
- abstention recall = correct abstentions / all cases requiring abstention;
- false recommendation rate = unsupported recommendations / all unsupported cases;
- abstention false-positive rate = abstentions for cases with complete evidence;
- coverage for supported and partial cases.

For dosage claims, a separate claim-level review should compare every numeric chemical claim against the source page and applicable region/crop/stage.

### Minimum experiments

1. Create 100-300 expert-labeled query/advisory cases.
2. Include 50% insufficient/context-mismatch cases to avoid an overly easy positive-only set.
3. Independently label correct recommendation and abstention decisions.
4. Evaluate retrieval and final synthesis separately.
5. Report false recommendation and correct abstention rates with confidence intervals.
6. Repeat at least some cases with and without mock/provider variability if external providers are used.

## 5. Structured agricultural interaction dataset generation

### Status

**Implemented and the actual SQLite database is directly verified.**

Direct inspection on 2026-11-29 succeeded.

The database is `data/interactions.db`. It contains the `farmer_interactions` table and **892 rows**.

### Verified schema

`DatasetService._init_db` and direct SQLite inspection show:

| Column | SQLite type |
|---|---|
| `interaction_id` | TEXT PRIMARY KEY |
| `timestamp` | TEXT NOT NULL |
| `query` | TEXT NOT NULL |
| `crop` | TEXT NOT NULL |
| `location` | TEXT |
| `intent` | TEXT |
| `crop_stage` | TEXT |
| `weather_summary` | TEXT |
| `advisory` | TEXT NOT NULL |
| `evidence_grounded` | INTEGER NOT NULL |
| `source_count` | INTEGER NOT NULL |
| `raw_sources_json` | TEXT |
| `created_at` | TIMESTAMP DEFAULT CURRENT_TIMESTAMP |

The API response schema additionally exposes multi-intent and evidence-status fields, while those fields are not stored as separate columns.

### Exact source files/functions

- `app/services/dataset_service.py`: `_init_db`, `log_interaction`, `list_interactions`, `count_interactions`, `export_jsonl`, `export_csv`.
- `app/api/advisory.py`: UUID/timestamp creation and `log_interaction` call.
- `app/core/schemas.py`: `InteractionRecord`, `InteractionListResponse`.
- `tests/test_dataset.py`: persistence, filtering, pagination and export tests.

### Existing tests

- dataset log/list;
- crop, intent and grounding filters;
- pagination;
- JSONL/CSV export;
- malformed source JSON;
- export non-mutation.

### Available experimental results

The database count is 892. Crop, intent and evidence-status distributions were not assessed and should not be published until privacy and data-quality review is complete.

### Missing evidence

- duplicate/query-quality distribution;
- crop and intent distribution;
- evidence-grounded versus insufficient distribution;
- timestamp range;
- malformed or duplicate citations;
- data-license/privacy statement;
- whether all 892 rows are synthetic, test-created or real farmer interactions;
- provenance for no-weather, no-location and partial-support records.

The database should not be described as a real-world farmer dataset unless provenance confirms real farmer use.

### Minimum experiments

1. Generate a direct, read-only distribution report:
   - crop;
   - intent;
   - evidence_grounded;
   - source_count;
   - location completeness;
   - timestamp range;
   - duplicate queries/IDs.
2. Separate test artifacts from actual usage before publication.
3. Perform privacy and sensitive-information review.
4. Have experts label a stratified sample for query validity and advisory quality.
5. Document export and reproducibility with an explicit schema version.

## Cross-contribution publication readiness

| Contribution | Implementation | Automated evidence | Experimental evidence | Publication status |
|---|---|---|---|---|
| Five-crop Indian knowledge base | Implemented | Source/chunker/ingestion tests | Source inventory only | Implemented, coverage validation needed |
| Hybrid RRF retrieval | Implemented | Fusion/RRF/reranker tests | No valid ground truth | Mechanism proved, quality unproved |
| Applicability validation | Implemented | Extensive focused tests | No expert metric set | Safety behavior needs validation |
| Evidence abstention | Implemented | Selected positive/negative tests | No false-recommendation rate | Safety behavior needs measurement |
| Interaction dataset | Implemented | Persistence/export tests | 892-row database, origin unknown | Dataset generation proved, dataset validity unknown |

## Minimum publication package

A defensible publication should include:

1. A frozen, independently human-annotated retrieval test set.
2. A frozen advisor-level expert test set containing safe recommendations and required abstentions.
3. Isolated semantic-only, lexical-only and RRF hybrid configurations.
4. Per-crop, per-intent and per-region results.
5. Inter-annotator agreement and confidence intervals.
6. False recommendation and false abstention rates.
7. Explicit characterization of the 892-row interaction database, including whether it contains test, synthetic or real interactions.
8. Independent literature evidence supporting the stated research gap and novelty claim.

## Known no-claim items

No claim is supported for:

- improved farmer yield or income;
- water savings or emissions reduction;
- real-world farmer adoption;
- multilingual or mobile deployment;
- IoT soil sensors;
- LLM provider/model superiority;
- retrieval accuracy;
- advisory agronomic accuracy;
- publication novelty.
