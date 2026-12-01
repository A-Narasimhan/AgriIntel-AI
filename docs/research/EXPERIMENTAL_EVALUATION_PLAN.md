# Minimal Reproducible Experimental Evaluation Plan

**Assessment date:** 2026-11-29  
**Repository branch:** `integration/audit-consolidated`  
**Repository commit:** `b8583b366181c95cfa050832048cef6fbe28f43a`

This plan uses the existing implementation and evaluation artifacts. It does not propose new application features. It does not modify existing annotations or the ChromaDB collection.

## 1. Existing 25-query pilot: exact annotation state

### Query distribution

The pilot JSON contains exactly **25 queries**:

| Crop | Queries |
|---|---:|
| Rice | 5 |
| Cotton | 5 |
| Maize | 5 |
| Groundnut | 5 |
| Soybean | 5 |

The intent distribution is:

| Intent | Queries |
|---|---:|
| Disease | 5 |
| Irrigation | 5 |
| Cultivation | 4 |
| Harvesting | 5 |
| Crop growth | 3 |
| Pest | 2 |
| Nutrient management | 1 |

There are 25 pilot queries, but only five irrigation and five disease/crop growth examples in the relevant categories. Nutrient management is not adequately represented.

### Query-chunk pair state

`pilot_annotation_working.csv` contains exactly:

- **240 query-chunk pairs**;
- **25 unique queries**;
- **240 unique query/chunk pairs**;
- 182 unique chunks;
- 116 label-2 rows;
- 90 label-1 rows;
- 34 label-0 rows.

`pilot_annotation_sheet.csv` contains 240 pair rows, but its `relevance_label` column is blank in the checked-out file.

The original benchmark and 25-query pilot have empty `relevant_chunk_ids`, empty `relevance_labels`, and `annotation_status: awaiting_human_annotation`. They are not ground truth.

The QC report documents that the working labels were produced by a temporary similarity/heuristic script. It also states that 20 labels were manually populated before the script and were not overwritten. This is a provenance statement, not independent query-chunk ground truth:

- The working labels are not a reproducible two-reviewer judgment set.
- The 20 manually populated labels cannot be linked to reviewer identities or independent adjudication from the CSV files.
- The 220 remaining working labels were not human verified.

### Genuine human-verified labels

Using the explicit `final_relevance_label` field as the definition of a finalized human-review decision:

- `pilot_annotation_human_review.csv` has **125 candidate pairs**;
- **19 pairs have nonblank `final_relevance_label`**;
- **106 pairs have blank `final_relevance_label`**;
- final label distribution: 12 label 0, 3 label 1, 4 label 2.

Therefore, the only conclusively human-finalized pair-level count is **19 of 240 working pairs**.

There is no complete human ground-truth set for a query. No precision, recall, MRR or nDCG metric should be reported using the 19 rows alone.

### Conflicts and heuristic status

Within the 125-row human-review subset:

- Existing label differs from the `suggested_label` on **110 rows**;
- Suggested label differs from the final label on 11 rows;
- Existing label differs from the final label on **14 rows**.
- The four 14-row conflict examples in the current file compare heuristic/working labels with the 19 finalized values.

The conflict results show that a heuristic label is not reliable ground truth. The 106 blank final labels remain incomplete.

The 240-row working label distribution is preliminary, not a verified annotation set.

## 2. Minimal balanced benchmark

### Target benchmark size

Use a primary retrieval benchmark of **50 queries**:

- 10 queries per crop;
- 2 disease queries per crop;
- 2 irrigation queries per crop;
- 2 nutrient-management queries per crop;
- 2 growth-stage or crop-growth queries per crop;
- 2 pest/cultivation/harvest queries per crop.

This yields 50 queries, 10 per crop, with disease, irrigation, nutrient management and explicit growth-stage coverage.

For higher-confidence publication, the next expansion should be **100 queries**:

- 20 per crop;
- 4 representative examples for each of five intents or stages.

The 50-query benchmark is the minimum phase-one set. The 100-query set is the preferred research set.

### Preserve retrievable evidence

Every query must meet these conditions before it enters the benchmark:

- the target crop is named or inferable;
- the expected evidence page exists in the current ChromaDB corpus;
- the query's crop, region and stage are not contradictory;
- the source is not an OCR-pending document;
- at least one human reviewer can identify the relevant passage.

Do not use OCR-pending documents as positive ground truth until text extraction is verified.

### Minimum query categories

For all five crops, the primary set should include:

| Category | Minimum per crop | Minimum total |
|---|---:|---:|
| Disease | 2 | 10 |
| Irrigation | 2 | 10 |
| Nutrient management | 2 | 10 |
| Growth-stage | 2 | 10 |
| Pest/cultivation/harvest | 2 | 10 |

Where a crop lacks source support for a proposed category, mark that query as an intended abstention case, not as a positive relevance case. Do not invent source support.

The 25 existing pilot queries should be used as seed queries where they remain source-supported. They should not be copied into the new benchmark with their working heuristic labels.

## 3. Annotation protocol

### Relevance labels

Each query-chunk pair receives a graded label:

- `2` = directly answers a material part of the query and matches crop, stage and regional scope;
- `1` = useful complementary evidence, but not complete by itself;
- `0` = not relevant, wrong crop, wrong stage, wrong region or contradictory.

Binary retrieval metrics treat labels `1` and `2` as relevant.

### Candidate pool

For each query, create a union of candidates retrieved by:

- existing semantic retrieval;
- existing lexical retrieval;
- the existing hybrid RRF configuration;
- the current enhanced pipeline.

A fixed top-k of 5 is sufficient for the primary metrics. Retain up to 20 candidates for pool construction, then annotate unique chunk IDs.

For the 50-query benchmark, expected annotation volume is:

- 50 queries;
- 8-12 unique candidates per query;
- approximately **500 pair judgments** for planning;
- two independent judgments for a 20-30% overlap subset;
- one adjudication pass for disagreements.

For the 100-query benchmark:

- approximately **1,000 pair judgments** at 10 candidates per query;
- stronger cross-crop and stage coverage.

Only pairs from the controlled current corpus should be annotated.

### Annotation workflow

1. Freeze the PDF/ChromaDB corpus identifier.
2. Export candidates without configuration names to avoid position bias.
3. Annotate each pair against the source passage and source page.
4. Assign independent labels to at least 20% of pairs.
5. Measure Cohen's kappa or observed agreement.
6. Adjudicate disagreements into a frozen benchmark copy.
7. Do not update or overwrite `pilot_annotation_working.csv`, `pilot_annotation_sheet.csv`, or existing benchmark JSON files.

Store a separate controlled annotation artifact outside the existing files, for example `data/evaluation/frozen_benchmark.json`, only after explicit validation. Application code and the existing ChromaDB collection remain unchanged.

## 4. Retrieval configurations

### Configuration A: lexical-only

Use `_lexical_search(query, crop, top_k=20)` or an evaluator wrapper around it.

For an isolated lexical baseline:

- no crop filter unless explicitly specified;
- no intent filter;
- no stage score;
- no RRF;
- no reranking.

This configuration is not public in the current API and may be called only by a non-production evaluator change.

### Configuration B: semantic-only

Call `RetrievalService.retrieve` with:

- `mode="baseline"`;
- `hybrid=False`;
- `rerank=False`;
- no enhanced intent/stage ranking.

This provides an isolated vector-search baseline.

### Configuration C: hybrid RRF

Call `RetrievalService.retrieve` with:

- `mode="enhanced"`;
- `hybrid=True`;
- `rerank=False`;
- semantic and lexical candidate retrieval;
- RRF before the existing enhanced filters/ranking.

This isolates RRF from optional reranking.

### Configuration D: current retrieval pipeline

Use the production default behavior:

- `mode="enhanced"`;
- `hybrid=None` or `True`;
- crop filter;
- intent filter;
- growth-stage ranking;
- regional filtering;
- deduplication;
- RRF;
- reranker setting as configured.

The reranker must be reported separately as `enabled` or `disabled`. Do not evaluate a reranker that is unavailable or automatically failed.

### Existing evaluator support

The existing `scripts/evaluate_retrieval.py` can currently compare:

- baseline semantic retrieval;
- crop-aware semantic retrieval;
- crop/intent/stage semantic retrieval;
- hybrid RRF plus optional reranker.

Its `CONFIGURATIONS` structure currently conflates crop/intent/stage controls with retrieval mode. A minimal evaluator change should add a lexical-only configuration and isolate hybrid RRF from reranking.

## 5. Metric definitions

Do not calculate metrics until the frozen benchmark has valid query-level relevance labels.

### MRR

For query q:

\[
MRR_q =
\begin{cases}
1/rank_1 & \text{if the first relevant chunk appears at rank }rank_1\\
0 & \text{if no label-1 or label-2 chunk appears in top 5}
\end{cases}
\]

Report mean MRR over all valid queries.

### Precision@5

For query q:

\[
P@5_q = \frac{|R_q \cap T_{q,5}|}{5}
\]

where `R_q` contains labels 1 or 2 and `T_{q,5}` is the retrieved top five.

Report mean Precision@5.

If fewer than five unique chunks are returned, the denominator remains 5, not the number returned.

### Recall@5

\[
R@5_q = \frac{|R_q \cap T_{q,5}|}{|R_q|}
\]

If `R_q` is empty, the query is an abstention query or the ground truth is incomplete. Exclude it from retrieval metrics and report it separately.

### nDCG@5

For graded relevance labels `r_i`:

\[
DCG@5_q=\sum_{i=1}^{5}\frac{2^{r_i}-1}{\log_2(i+1)}
\]

For the ideal ranking:

\[
IDCG@5_q=\sum_{i=1}^{5}\frac{2^{r_i^{*}}-1}{\log_2(i+1)}
\]

where `r_i^*` is the ideal ordering of annotated relevance grades.

Then:

\[
nDCG@5_q=\frac{DCG@5_q}{IDCG@5_q}
\]

Report mean nDCG@5 across valid queries.

An alternative linear gain (`gain=r_i`) may be used only if declared consistently. The primary plan uses exponential gain `2^rel - 1`.

### Statistical reporting

For each metric:

- report mean;
- report standard deviation;
- report 95% bootstrap confidence intervals;
- report per-crop macro averages;
- report per-intent averages;
- run paired significance testing or bootstrap differences between configurations.

Do not report a metric from the 19-pair sample or from an incomplete benchmark.

## 6. Separate mismatch and abstention tests

### Crop mismatch

Create 20-30 query-chunk pairs or advisory cases where:

- the passage belongs to another crop;
- the selected crop is explicit;
- the passage contains the named pest/disease but metadata conflicts.

Measures:

- crop mismatch rejection rate;
- cross-crop false acceptance rate;
- HTTP 400 crop-conflict behavior.

Existing tests cover representative mismatches in `tests/test_advisory_pipeline.py` and `tests/test_retrieval_service.py`.

### Geographic mismatch

Create at least 20 cases across:

- applicable general evidence;
- applicable local state evidence;
- inapplicable Gujarat/South Saurashtra evidence;
- inapplicable Maharashtra evidence;
- Guntur/Andhra Pradesh evidence;
- no regional scope.

Measures:

- geographic false-acceptance rate;
- geographic false-abstention rate;
- correct regional caveat rate.

Existing Guntur and Maharashtra/Indore tests can seed this set.

### Growth-stage mismatch

Create 20-30 cases:

- valid matching stage;
- flowering versus pegging;
- vegetative versus boll/pod/grain formation;
- maturity versus seedling.

Measures:

- stage mismatch rejection rate;
- valid stage retention rate;
- stage false-recommendation rate.

Existing stage tests can be rerun unchanged.

### Evidence-based abstention

Create 40-50 query/advisory cases:

- no relevant evidence;
- wrong crop evidence;
- wrong region evidence;
- wrong stage evidence;
- partial multi-intent evidence;
- incomplete pesticide/fungicide dosage;
- complete and source-supported dosage.

Measure:

- abstention precision;
- abstention recall;
- false recommendation rate;
- false abstention rate;
- partial-support precision.

The relevant response fields are:

- `evidence_status`;
- `evidence_grounded`;
- `supported_intents`;
- `unsupported_intents`;
- `sources`.

For dose claims, compare every numeric claim against the source page and verify crop, region and stage applicability.

## 7. Existing code versus evaluator changes

### Can be completed with existing code

- Re-run the 174-test pytest suite.
- Re-run existing retrieval benchmark candidate output.
- Run existing crop, region and stage unit tests.
- Run existing Guntur partial-support test.
- Export lexical candidates directly from `_lexical_search`.
- Export semantic candidates directly through `vector_store.search`.
- Export RRF candidates through `retrieve(hybrid=True)`.
- Export current enhanced-pipeline candidates.
- Generate candidate union spreadsheets.
- Use existing test fixtures for mismatch and abstention cases.
- Directly inspect SQLite schema and rows.

### Requires minimal evaluator changes only

No production application change is required. Potential evaluation-script changes are limited to:

- add `lexical_only` configuration support;
- isolate RRF from reranking;
- add nDCG@5;
- accept a frozen external annotation JSON/CSV;
- report macro and per-crop/per-intent metrics;
- add bootstrap confidence intervals;
- add separate mismatch and abstention test runners;
- write outputs to a new evaluation directory rather than overwriting existing files.

The existing scripts use top-k 5 and already implement binary P@5, R@5 and MRR. nDCG is the main missing metric.

## 8. Estimated effort and annotation requirements

### Minimum research set

- 50 queries;
- 10 per crop;
- 500 approximately annotated query-chunk pairs;
- 100 independent overlap pairs;
- 20-30 reviewer disagreements adjudicated;
- 40-50 abstention cases;
- 20 crop mismatch cases;
- 20 geographic mismatch cases;
- 20 stage mismatch cases.

### Recommended research set

- 100 queries;
- 20 per crop;
- approximately 1,000 annotated query-chunk pairs;
- 200-300 independent overlap pairs;
- 80-100 abstention cases;
- 30 crop mismatch cases;
- 30 geographic mismatch cases;
- 30 stage mismatch cases.

The 50-query set is the minimum for an internally valid pilot. It is not enough for strong publication claims. The 100-query set is the better minimum for five-crop, per-intent and cross-region reporting.

## 9. Prioritized checklist

### Priority 1: freeze corpus and ground truth

- [ ] Record the final commit and ChromaDB collection count.
- [ ] Create a frozen 50-query benchmark with 10 queries per crop.
- [ ] Add disease, irrigation, nutrient, growth-stage and supporting-intent categories.
- [ ] Mark OCR-pending and unsupported evidence separately.
- [ ] Export unique query-chunk candidates.
- [ ] Obtain independent 0/1/2 labels.
- [ ] Add 20-30% inter-annotator overlap.
- [ ] Adjudicate disagreements.
- [ ] Freeze the benchmark JSON/CSV with no heuristic labels.

### Priority 2: retrieval experiment

- [ ] Run lexical-only candidate retrieval.
- [ ] Run semantic-only retrieval.
- [ ] Run hybrid RRF retrieval without reranking.
- [ ] Run hybrid RRF with the current reranker setting only if reproducible.
- [ ] Run the current enhanced pipeline.
- [ ] Calculate MRR, P@5, R@5 and nDCG@5.
- [ ] Report confidence intervals and per-crop/per-intent results.
- [ ] Preserve raw candidate logs and metrics in a new output directory.

### Priority 3: applicability and abstention

- [ ] Create crop-mismatch test set.
- [ ] Create geographic-mismatch test set.
- [ ] Create growth-stage-mismatch test set.
- [ ] Create insufficient-evidence test set.
- [ ] Create partial-support test set.
- [ ] Create numeric chemical-dose test set.
- [ ] Calculate false recommendation, abstention recall and abstention precision.
- [ ] Re-run existing pytest tests.

### Priority 4: reporting

- [ ] Do not report the 19 finalized labels as a complete benchmark.
- [ ] Do not report the 240 working labels as human ground truth.
- [ ] Do not report candidate latency as a retrieval-quality metric.
- [ ] Report reranker disabled/unavailable status explicitly.
- [ ] Report OCR-pending and region limitations.
- [ ] Avoid novelty claims until literature evidence is reviewed separately.

## 10. Final publication gate

The experiment is reproducible only after:

1. A frozen human-labeled retrieval benchmark exists;
2. Independent relevance labels are complete;
3. The lexical-only baseline is added to the evaluator;
4. nDCG@5 is implemented;
5. Crop, region and stage mismatches are measured;
6. Abstention correctness is measured by experts;
7. Raw outputs and configuration details are retained.
