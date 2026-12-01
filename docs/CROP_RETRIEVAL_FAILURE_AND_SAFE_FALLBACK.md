# Crop Retrieval Failure and Safe Fallback

## Executive finding

The reported Groundnut Tikka failure was **not caused by an absent Groundnut
PDF or an empty Groundnut index**. A source passage was retrieved from
page 25, but the prior chemical-evidence validator did not accept its exact
seed-treatment representation and the final sanitizer could discard the
source-backed text. A narrow, source-aware correction already present in the
working tree recognizes the exact Thiram 4.5 g/kg seed-treatment evidence
without relaxing chemical checks globally.

The review also found that intent-level coverage alone could mark a compound
question fully supported when only one requested part (for example, treatment)
had evidence. This change tracks explicit disease-cause and disease-symptom
gaps separately. Supported content remains cited; the response is marked
limited, does not infer a cause or diagnosis, and adds conservative next steps.

## Groundnut query trace

Query:

> What causes Tikka leaf spot in groundnut and how is it controlled?

| Stage | Verified result |
|---|---|
| PDF availability | Groundnut source PDFs exist: production guide (35 pages), production technologies (78 pages), and protection technologies (32 pages). |
| Extraction / chunking | Relevant page-25 text is present in the live collection. Current ingestion settings are 300-character chunks and 50-character overlap. |
| Metadata | The retrieved page-25 vector has Groundnut crop and source/page provenance. The live audit found no missing source, crop, page, year, or topic field. |
| Live Chroma | Groundnut has 638 vectors across the three indexed PDFs. This query returned four retrieval candidates; validated advisory evidence cited page 25 of the protection technologies bulletin. |
| Retrieval path | Semantic Chroma and lexical candidates are combined by RRF, then crop/intent and evidence-applicability filters are applied. |
| Evidence / safety | Page 25 states: “Seed treatment with Thiram at the rate of 4.5g per kg of seed will control fungal diseases like Leaf Blight, Leaf Spot.” The narrow validation exception accepts this source-backed seed-treatment form. The evidence does not establish a causal organism for the user's “what causes” part. |
| Response | `disease` remains supported for the control evidence; `disease_cause` is explicitly uncovered. The state is `limited_evidence_precaution`, the advisory is not fully grounded, the source citation is retained, and the response says no cause or diagnosis is inferred. |

The earlier observed strict-abstention response is therefore explained by the
evidence/chemical validation and sanitizer boundary, not by missing source
documents. Do not interpret the accepted page-25 seed-treatment passage as
proof that the user's observed plants have Tikka disease.

## Corpus and index reconciliation

Read-only inspection of the current live collection found 1,483 vectors:

| Crop | PDFs in inventory | Live vectors | Source files represented in Chroma |
|---|---:|---:|---|
| Rice | 1 | 313 | 1 |
| Cotton | 3 | 164 | 2 |
| Maize | 1 | 261 | 1 |
| Groundnut | 3 | 638 | 3 |
| Soybean | 1 | 107 | 1 |

The cotton pink-bollworm leaflet is scanned and OCR-pending; it has no vectors.
All live vector rows had nonempty `source`, `crop`, `page`, `year`, and `topic`
metadata.

A separate re-extraction dry run using current code/settings produced 3,909
candidate chunks: rice 1,056; cotton 558; maize 889; groundnut 1,023; soybean
383. These are **not indexed counts**. The mismatch with 1,483 live vectors
remains an index/source rechunking discrepancy. No collection rebuild, database
deletion, or source/dataset modification was performed to force the counts to
match.

## Live query replays

The following queries were run through the current retrieval and deterministic
advisory services. They are diagnostic examples, not an exhaustive coverage
study or agronomic validation.

| Crop | Query | Retrieved candidates | Outcome |
|---|---|---:|---|
| Groundnut | “What causes Tikka leaf spot in groundnut and how is it controlled?” | 4 | Limited evidence; page 25 supports control text, but cause is not established. |
| Groundnut | “How can groundnut leaf spot be identified?” | 4 | Limited evidence; retrieved text did not establish identifying symptoms. No diagnosis is inferred. |
| Groundnut | “What pesticide dose should I apply for Tikka leaf spot in groundnut?” | 4 | No safe recommendation; no actionable dose is emitted. |
| Rice | “How can blast disease be managed in rice?” | 4 | Evidence-supported; source pages 33, 32, and 87 were cited. |
| Cotton | “How should whitefly be monitored and managed in cotton?” | 2 | Evidence-supported; source pages 22 and 13 were cited. |
| Maize | “How can fall armyworm damage be identified and managed in maize?” | 4 | Evidence-supported; source pages 35, 10, 49, and 37 were cited. |
| Soybean | “How should semiloopers and defoliating caterpillars be managed in soybean?” | 3 | Evidence-supported; source pages 24 and 3 were cited. |
| Soybean | “What causes yellow mosaic in soybean and how is it managed?” | 0 | No safe recommendation; no supporting chunks returned. |

These examples show both successful retrieval and a genuine evidence gap. A
retrieved vector is not automatically sufficient evidence for every part of a
query.

## Retrieval-to-response path

1. `POST /advisory` uses query understanding to resolve crop, intent, and
   growth stage; explicitly recognized crops outside the five-crop scope are
   rejected rather than silently remapped.
2. `RetrievalService.retrieve` embeds the query, obtains semantic Chroma
   candidates and BM25-style lexical candidates, fuses ranked lists with RRF,
   then applies crop, intent, stage, regional, and duplicate filters.
3. The current setting enables enhanced retrieval and disables the optional
   cross-encoder reranker.
4. `LLMService` validates evidence by crop and intent, checks chemical details
   and dose completeness, and assembles source excerpts. The current
   `mock` provider setting selects deterministic, source-grounded synthesis,
   not an external LLM.
5. The API returns citations and the `evidence_status`, `advisory_state`,
   `supported_intents`, `unsupported_intents`, and `evidence_grounded` fields,
   then logs the interaction to SQLite.

## Safe fallback behavior

The response visibly distinguishes three states:

1. **Evidence-supported advisory** — validated source evidence supports the
   requested intent/aspects; citations remain attached.
2. **Limited evidence — general precautions only** — some relevant evidence
   supports part of the query, but a requested intent, disease cause, or
   symptom-identification aspect is not established. The response retains
   supported material, names the evidence gap, and avoids filling it with
   guesses.
3. **No safe recommendation available** — no applicable evidence is found.
   The response says so and gives a safe next action rather than a fabricated
   crop-specific recommendation.

For limited/no-evidence cases, the existing follow-up asks for symptoms,
affected plant part, duration, growth stage, and location; labels precautions
as general rather than diagnosis/treatment; warns not to apply pesticides or
fungicides or alter fertilizer doses based solely on the uncertain response;
and recommends confirmation by the local KVK or an ICAR agricultural extension
officer. It does not invent a disease diagnosis, chemical, or dose.

Requests for recognized crops outside the five supported crops return an
out-of-scope error. Chemical recommendations remain subject to source, target,
crop, formulation, dose, and application-context checks; confidence thresholds
were not lowered globally.

## Regression changes and tests

The working implementation now:

- recognizes singular/plural tomato and potato names when rejecting
  unsupported crops;
- distinguishes explicit disease-cause and symptom-identification evidence
  gaps from supported management evidence;
- marks those compound answers partial, retains citations for supported
  evidence, and appends the labelled safety fallback;
- preserves existing crop/intent evidence gates and chemical-dose checks.

Regression coverage includes all three advisory states; each of the five
supported crops; unsupported crop handling; a Groundnut source-backed
treatment-plus-unverified-cause query; and chemical-treatment requests without
adequate evidence.

Validation completed:

- Focused advisory pipeline: **88 passed**, 1 existing Starlette deprecation
  warning.
- Full backend suite: **204 passed**, 1 Starlette deprecation warning.
- Frontend `npm run lint`: passed.
- Frontend `npm run build`: passed.

The tests verify software response behavior, not agronomic correctness. Human
agronomic review, complete retrieval labels, field trials, farmer outcomes,
and validation of recommended practices remain outstanding.

## Relevant files

- [`app/services/retrieval_service.py`](../app/services/retrieval_service.py)
- [`app/services/llm_service.py`](../app/services/llm_service.py)
- [`app/services/query_service.py`](../app/services/query_service.py)
- [`app/api/advisory.py`](../app/api/advisory.py)
- [`tests/test_advisory_pipeline.py`](../tests/test_advisory_pipeline.py)
- [`diagnostics/MULTICROP_ADVISORY_DIAGNOSTIC_REPORT.md`](../diagnostics/MULTICROP_ADVISORY_DIAGNOSTIC_REPORT.md)
- [`report_output/report-evidence/crop_knowledge_base_inventory.json`](../report_output/report-evidence/crop_knowledge_base_inventory.json)
