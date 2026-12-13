# AgriIntel AI baseline protection and KB reconciliation

Audit date: 2026-10-30 (local repository time)

## Baseline snapshot

- Git commit: `12cfbb8d4d78a4dc1a31aeb4e496d021f667568a` (`feat: improve AgriIntel AI dashboard`).
- Working tree: branch `teammate-kb`, ahead 4 of `origin/teammate-kb`; pre-existing changes: modified `frontend/src/App.jsx`; untracked `app/services/llm_service.py.bak`, `data/chroma_backup_20261015_185618/`, `diagnostics/`, `fix_llm_method.py`, and `ntent review_diff.txt`.
- Pytest baseline: **80 passed**, 1 deprecation warning, in 431.20 seconds (7:11).
- Chroma collection `agri_knowledge`: **1,205** stored vectors.
- Registered PDFs: 9; OCR-pending sources: 1.

The complete read-only ID/metadata inventory is in [baseline_vector_inventory_20261030.json](./baseline_vector_inventory_20261030.json). It contains stored IDs, documents, metadata, recomputed expected IDs, and comparison sets. No vector writes were performed.

## Vector reconciliation

- Recomputed expected IDs: **1,134**.
- Stored IDs: **1,205**.
- Expected and stored: **373** unique IDs.
- Expected but missing: **761**.
- Stored but unexpected: **832**.
- Duplicate expected IDs: **0** IDs (0 occurrences).
- Duplicate stored IDs: **0** IDs (0 occurrences).

### Per-source counts

| Source | Crop | PDF pages | Extracted chars | Recomputed chunks | Stored chunks | Delta | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `rice_production_and_protection.pdf` | rice | 101 | 261,645 | 296 | 313 | +17 | indexed_candidate |
| `cotton_production_and_protection.pdf` | cotton | 47 | 135,107 | 141 | 151 | +10 | indexed_candidate |
| `cotton_cicr_technologies.pdf` | cotton | 6 | 8,536 | 11 | 13 | +2 | indexed_candidate |
| `cotton_pbw_management_cicr.pdf` | cotton | 1 | 0 | 0 | 0 | +0 | ocr_pending |
| `maize_production_and_protection.pdf` | maize | 81 | 227,676 | 248 | 261 | +13 | indexed_candidate |
| `groundnut_production_guide.pdf` | groundnut | 35 | 98,585 | 96 | 103 | +7 | indexed_candidate |
| `groundnut_production_technologies_iigr.pdf` | groundnut | 78 | 145,077 | 189 | 203 | +14 | indexed_candidate |
| `groundnut_protection_technologies_iigr.pdf` | groundnut | 32 | 35,835 | 53 | 54 | +1 | indexed_candidate |
| `soybean_management_advisory.pdf` | soybean | 34 | 100,898 | 100 | 107 | +7 | indexed_candidate |

### Per-crop counts

| Crop | Recomputed expected | Stored | Delta |
|---|---:|---:|---:|
| cotton | 152 | 164 | +12 |
| groundnut | 338 | 360 | +22 |
| maize | 248 | 261 | +13 |
| rice | 296 | 313 | +17 |
| soybean | 100 | 107 | +7 |

## Chunking diagnostic reconciliation

The current ingestion implementation uses page-local text, glyph normalization (`?` to `f` and common ligatures), `chunk_size=1000`, `chunk_overlap=100`, minimum chunk length 40, paragraph/sentence splitting, and crop filtering before ID generation. The expected-ID recomputation used those exact functions and parameters without embedding or Chroma writes.

- Recomputed chunk lengths: {'count': 1134, 'min': 2, 'max': 2747, 'mean': 782.87, 'median': 891.5, 'under_40': 3, 'over_1000': 4, 'at_or_below_1000': 1130}
- Stored inventory document lengths: {'count': 1205, 'min': 2, 'max': 2747, 'mean': 811.32, 'median': 906, 'under_40': 3, 'over_1000': 5, 'at_or_below_1000': 1200}
- These are different diagnostic populations: recomputed lengths describe the current PDFs and implementation; stored lengths describe what is actually persisted. They should not be compared as if they were the same run.
- The existing `diagnostics/cotton_irrigation_grounding.txt` is a retrieval/Unicode diagnostic and does not provide an aggregate chunk-length result; its 500-character excerpts are display truncation, not chunk lengths.

## PDF extraction and OCR-pending sources

| Source | Pages | Extracted text chars | OCR status |
|---|---:|---:|---|
| `rice_production_and_protection.pdf` | 101 | 261,645 | not required |
| `cotton_production_and_protection.pdf` | 47 | 135,107 | not required |
| `cotton_cicr_technologies.pdf` | 6 | 8,536 | not required |
| `cotton_pbw_management_cicr.pdf` | 1 | 0 | pending |
| `maize_production_and_protection.pdf` | 81 | 227,676 | not required |
| `groundnut_production_guide.pdf` | 35 | 98,585 | not required |
| `groundnut_production_technologies_iigr.pdf` | 78 | 145,077 | not required |
| `groundnut_protection_technologies_iigr.pdf` | 32 | 35,835 | not required |
| `soybean_management_advisory.pdf` | 34 | 100,898 | not required |

## Risks and recommended corrective actions

1. **Reconciliation is not zero-delta until the set comparison is reviewed.** Treat every missing or unexpected ID as a controlled data-integrity discrepancy; do not rebuild until the cause is approved.
2. **The OCR-pending cotton leaflet is intentionally excluded by the current ingestion guard.** Run OCR into a separate reviewed artifact, verify extraction quality and crop relevance, then ingest only after approval.
3. **Chunk IDs are sensitive to extraction, normalization, filtering, and chunk-index ordering.** Pin the exact ingestion commit and parameters for any remediation; otherwise a re-run can create apparently new IDs.
4. **The builder script is destructive** (`vector_store.clear()` before ingestion). Do not use it for reconciliation or remediation without a separately approved backup/restore procedure.
5. **Metadata inventory is sensitive operational data.** Keep the JSON artifact access-controlled and do not include interaction database contents or environment/API secrets.

## Scope and protection statement

- No application source code, dependency manifest, configuration, interaction database, or Chroma vector was modified.
- Chroma access was read-only (`get_collection`, `count`, `get`); no `upsert`, `delete`, `clear`, or collection rebuild was called.
- This task stops at report production; implementation changes require explicit approval.
