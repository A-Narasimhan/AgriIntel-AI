# Retrieval Benchmark Annotation Guide

The benchmark in `data/evaluation/retrieval_benchmark.json` contains 50 queries,
10 per crop. It is intentionally marked `awaiting_human_annotation`; empty
relevance fields are not ground truth.

For spreadsheet review, use the generated
`data/evaluation/retrieval_annotation_template.csv`. It contains fresh candidate
passages and blank label/notes columns. Candidate rows are copied from actual
retrieval results and retain their Chroma chunk IDs, source, and page.

## Annotation unit

Annotate retrieved chunks by `chunk_id` from the current Chroma collection. A
passage is relevant when it contains evidence that directly helps answer the
query for the specified crop and, where stated, growth stage. Topic-only metadata,
table-of-contents text, and generic crop mentions are not sufficient.

## Labels

- `2` — directly answers a material part of the query and has matching crop and
  provenance.
- `1` — useful supporting or complementary evidence, but incomplete on its own.
- `0` — not relevant, contradictory, empty, or only coincidental keyword overlap.

Examples:

- A rice blast passage describing blast lesions and control: `2`.
- A general rice cultivation passage that mentions disease prevention but does not
  answer the requested blast question: `1` if it is useful context, otherwise `0`.
- A cotton pest passage for a rice irrigation query: `0`.

Record all relevant IDs in `relevant_chunk_ids`, source filenames in
`relevant_source_documents`, and per-ID labels in `relevance_labels`. Record
uncertainty, conflicts, or missing evidence in `annotation_notes`.

## Procedure

1. Run the evaluator to export query-by-query candidates with text, scores,
   source, page, and chunk IDs.
2. Review candidates without using the configuration name to reduce bias.
3. Assign labels using the definitions above; keep complementary passages when
   they cover different requested aspects.
4. Verify source and page against the indexed document.
5. Have a second reviewer independently annotate a sample and resolve
   disagreements before reporting metrics.

Do not infer relevance from retrieval rank, expected topic strings, or an expected
filename. Until labels are populated and reviewed, Precision@5, Recall@5, and MRR
must be reported as unavailable.

The evaluator derives binary relevance transparently as `label > 0`; label `2`
and label `1` therefore count as relevant for Precision@5, Recall@5, MRR, and
Hit Rate@5. Graded labels remain in the annotation CSV/JSON for later analysis.
