# Pilot Annotation Quality-Control Summary

## Scope

This report audits [pilot_annotation_working.csv](../data/evaluation/pilot_results/pilot_annotation_working.csv) only. It does not modify, overwrite, or validate the original annotation sheet, benchmark, or retrieval results.

## Annotation method

The preliminary labels were created by a temporary session script named `complete_pilot_annotations.py`; the script is no longer present in the repository. No LLM call was made. The script used local `all-MiniLM-L6-v2` embeddings and cosine similarity against each query, with these rules for currently unlabelled rows:

- cosine similarity >= 0.42 and rank <= 5: label `2`
- cosine similarity >= 0.30: label `1`
- otherwise: label `0`
- If a detected crop name was absent from the passage, the script assigned label `0`.

The script processed only rows whose label was blank. It did not overwrite the 20 manually populated labels that existed before completion, including the first 10 manual labels. It also did not perform a human reading-based relevance judgment or inspect the guide for every candidate.

## Counts

- Total records: 240
- Unique query/chunk pairs: 240
- Missing labels: 0
- Existing label distribution: 2=116, 1=90, 0=34
- Records requiring automated human review: 125
- Review priorities: high=81, medium=44, low=0

## QC method and limitations

The QC report uses only automated, conservative screening:

- Query-to-passage lexical coverage
- Intent-specific vocabulary
- Explicit cross-crop name conflicts
- Conflicting growth-stage vocabulary
- Passage length and generic/table-of-contents indicators

These checks identify candidates for review; they do not establish ground-truth correctness. Suggested labels are heuristics, not human validation. Similarity can miss semantically relevant passages and can falsely favor keyword overlap. Crop and growth-stage checks are approximate and may both miss conflicts and produce false alarms.

## Human review guidance

Review [pilot_annotation_review.csv](../data/evaluation/pilot_results/pilot_annotation_review.csv) in priority order. Preserve the existing label and reviewer notes where there is insufficient evidence. Change labels only in a separately controlled human-annotated copy after direct passage review.

## Recommended next steps

1. Perform human review of high-priority records first.
2. Resolve disagreements in the working copy only after independent review.
3. Verify a random or stratified sample of unflagged records.
4. Update the benchmark ground-truth fields only after review is complete.
5. Do not run the retrieval evaluator or calculate final metrics until annotations are validated.
