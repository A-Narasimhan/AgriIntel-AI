# ChromaDB ID Drift Root-Cause Analysis

Audit date: 2026-10-30

## Executive conclusion

The current collection is **not reproducible from the current ingestion implementation**. The mismatch is not primarily an ID-hash or metadata filename problem. It is the combined result of historical ingestion behavior and later chunking changes:

1. The original chunker used the last 100 characters as overlap.
2. The current chunker uses sentence-boundary overlap.
3. Crop relevance filtering was later added and reindexes chunks after filtering.
4. PDF glyph normalization was later added (`ϐ` to `f` and common ligatures).

The strongest evidence is a historical replay using the original chunker plus current glyph normalization, with no crop filter:

| Replay | Candidate chunks | Stored IDs matched | Stored IDs unexpected | Stored records with exact text |
|---|---:|---:|---:|---:|
| Current normalized + sentence overlap + crop filter | 1,134 | 373 | 832 | 373 |
| Historical normalized + raw trailing overlap, no crop filter | 1,355 | 1,056 | 149 | 1,205 |

Every stored document's text was found in the historical normalized replay, although 149 stored IDs use a different page/chunk-index position than the replay. This indicates the stored collection contains useful historical evidence and that the dominant drift is chunk boundary/index evolution, not loss of document content.

The complete machine-readable comparison, including all stored records, metadata, ID sets, and examples, is in [chroma_id_drift_analysis_20261030.json](./data/chroma_id_drift_analysis_20261030.json).

## ID call chain

The current path is:

1. [`IngestionService.ingest_pdf`](./app/services/ingestion_service.py) opens each PDF with PyMuPDF.
2. `normalize_pdf_text()` replaces `ϐ` and ligatures.
3. [`chunk_page_text`](./app/rag/chunker.py) cleans, splits, overlaps, filters by crop, and reindexes retained chunks.
4. [`validate_chunk_metadata`](./app/rag/metadata.py) canonicalizes metadata.
5. [`create_chunk_id`](./app/rag/metadata.py) computes:

   `source_without_.pdf + _p{page} + _c{chunk_index} + first_8_chars_of_MD5(text)`

6. [`ChromaVectorStore.add_chunks`](./app/rag/vector_store.py) upserts by that ID.

Therefore, any change to extracted text, overlap text, filtering, or chunk index changes the ID even when the underlying source page is unchanged.

## Git-history evidence

- `35e0efb` contains the original chunker: raw trailing-character overlap and no crop filtering.
- `6401d2b` adds `normalize_pdf_text()` and changes ingestion from `page.get_text()` to normalized text.
- `792c631` adds crop relevance filtering and changes ingestion to pass `filter_crop=True`; the filtered list is then reindexed.
- The current commit is `12cfbb8d4d78a4dc1a31aeb4e496d021f667568a`.
- Git history shows no historical change to the ID format itself: it remains the source/page/index/MD5-prefix algorithm.
- The PDFs are present in the working tree and have the same source filenames used by the registry. The exact-text historical replay strongly argues against a broad PDF extraction replacement as the primary cause.

## Per-source mismatch table

This table uses the historical normalized replay because it is the closest identified predecessor to the stored index. It separates historical algorithm drift from the much larger current-code comparison.

| Source | Historical expected | Stored | Matching IDs | Expected missing | Stored unexpected |
|---|---:|---:|---:|---:|---:|
| `rice_production_and_protection.pdf` | 347 | 313 | 277 | 70 | 36 |
| `cotton_production_and_protection.pdf` | 178 | 151 | 125 | 53 | 26 |
| `cotton_cicr_technologies.pdf` | 13 | 13 | 13 | 0 | 0 |
| `maize_production_and_protection.pdf` | 297 | 261 | 222 | 75 | 39 |
| `groundnut_production_guide.pdf` | 129 | 103 | 80 | 49 | 23 |
| `groundnut_production_technologies_iigr.pdf` | 203 | 203 | 203 | 0 | 0 |
| `groundnut_protection_technologies_iigr.pdf` | 54 | 54 | 54 | 0 | 0 |
| `soybean_management_advisory.pdf` | 134 | 107 | 82 | 52 | 25 |
| **Total** | **1,355** | **1,205** | **1,056** | **299** | **149** |

The historical mismatch is concentrated in the four advisory-style sources. The three technical PDFs with stable matching counts reproduce exactly or nearly exactly, which further weakens the hypothesis of a global filename or ID-algorithm error.

## Discrepancy grouping

### By crop

Using current-code recomputation, stored versus expected counts are:

| Crop | Current expected | Stored | Current missing | Current unexpected |
|---|---:|---:|---:|---:|
| rice | 296 | 313 | 205 | 222 |
| cotton | 152 | 164 | 111 | 116 |
| maize | 248 | 261 | 177 | 190 |
| groundnut | 338 | 360 | 133 | 155 |
| soybean | 100 | 107 | 72 | 79 |

### By page and chunk index

All sources retain the same page coverage in the historical replay and stored inventory. The drift is within pages: 757 current same `(source, page, chunk_index)` positions have different IDs/content. The examples below show why: sentence-boundary overlap starts a current chunk at a different location than the historical raw-tail overlap, while the page and index remain nominally the same.

Crop filtering adds a second index effect: chunks rejected as cross-crop content are removed, then remaining chunks are renumbered from zero. This causes later chunks on the same page to receive different `cN` components even if their text is otherwise unchanged.

## Concrete examples

The full text is preserved in the JSON artifact; previews are shown here for readability.

1. **Matching ID**
   - ID: `cotton_cicr_technologies_p1_c0_c0ec0e4e`
   - Source/crop/page/index: `cotton_cicr_technologies.pdf`, cotton, page 1, chunk 0
   - Stored and historical-recomputed length: 882 characters
   - Both contain the same CICR technology table opening, including “Attractant Formulation for Whiteflies, Aphids and Thrips”.

2. **Unexpected stored ID**
   - ID: `cotton_production_and_protection_p10_c2_dc9946ba`
   - Source/crop/page/index: `cotton_production_and_protection.pdf`, cotton, page 10, chunk 2
   - Stored length: 480 characters
   - It begins mid-word (`rgence herbicide Butachlor`) and contains rice advisory content. This is historical raw-tail overlap/content, not a new source filename.

3. **Missing historical expected ID**
   - ID: `cotton_production_and_protection_p10_c2_7e040aa5`
   - Same source/page/index as example 2
   - Recomputed length: 949 characters
   - It begins with the preceding cotton advisory text and continues into “SOUTH GUJARAT Paddy”. The historical/current boundary assignment differs from the stored chunk.

4. **Missing historical continuation ID**
   - ID: `cotton_production_and_protection_p10_c3_dc9946ba`
   - Source/page/index: page 10, chunk 3
   - Recomputed length: 480 characters
   - It is the continuation beginning `rgence herbicide Butachlor`; the same text is stored under chunk index 2, proving an index shift rather than missing evidence.

5. **Historical/current same-position drift**
   - Source: `rice_production_and_protection.pdf`, page 1, chunk 1
   - Historical ID: `rice_production_and_protection_p1_c1_063c1bf9`, length 906
   - Current ID: `rice_production_and_protection_p1_c1_7e1c8080`, length 992
   - Both cover the same foreword region, but sentence-boundary overlap changes the beginning and end of the chunk, so the MD5 suffix changes.

6. **Historical/current same-position drift**
   - Source: `rice_production_and_protection.pdf`, page 1, chunk 2
   - Historical ID: `rice_production_and_protection_p1_c2_4c9c8382`, length 782
   - Current ID: `rice_production_and_protection_p1_c2_a0f3d9ba`
   - The historical chunk starts with the raw-tail continuation `orts to translate...`; the current chunk starts later at a sentence boundary and includes different subsequent text.

## Root-cause determination

| Candidate cause | Finding | Evidence |
|---|---|---|
| PDF extraction changes | Secondary or source-specific contributor, not the primary cause | Historical normalized replay finds the exact text of all 1,205 stored records. |
| Unicode normalization | Confirmed contributor to IDs | `6401d2b` added `ϐ`/ligature normalization; raw historical replay matches only 452 stored IDs, versus 1,056 with normalization. |
| Chunking changes | Confirmed primary contributor | Raw trailing overlap was replaced by sentence-boundary overlap; historical replay matches 1,056 IDs. |
| Chunk-index changes | Confirmed contributor | Crop filtering removes chunks and reindexes; same text appears under different `cN` positions. |
| Metadata/source filename changes | Not supported as a primary cause | Stored source filenames match registry filenames; the ID algorithm has not changed. |
| Different ID-generation algorithm | Not supported | Historical and current code use the same source/page/index/MD5-prefix structure. |

## Can the current index be reproduced?

Not exactly from the current implementation. A historical replay reproduces the stored **document content** and 1,056 of 1,205 IDs, but not the complete ID set. The remaining 149 stored IDs use positions that the replay does not assign, while 299 replay candidates are not stored. The current implementation reproduces only 373 stored IDs because its overlap and crop-filter behavior differ.

The collection is therefore usable evidence, but it is not safe to assume that a current-code rebuild is an identity-preserving operation.

## Safe remediation proposal

1. Preserve the current Chroma directory and the complete read-only inventory as immutable backups.
2. Do not use [`scripts/build_knowledge_base.py`](./scripts/build_knowledge_base.py) for remediation without changing its destructive clear-first workflow under an approved change; it currently clears the collection before ingestion.
3. Decide and document a canonical chunking contract: extraction normalization, overlap rule, crop filtering policy, minimum length, and ID version.
4. Build a new versioned collection or isolated Chroma directory using the approved contract. Never overwrite the current collection during validation.
5. Run an offline diff of IDs, page/crop/source counts, text hashes, and retrieval benchmark results against the preserved collection.
6. Keep an alias or explicit configuration switch so rollback to the current collection is immediate.
7. Address the OCR-pending cotton leaflet separately; do not silently add OCR output to the canonical collection.
8. Only after approval and successful benchmark comparison should the application switch collections.

## Risks of rebuilding

- Loss of currently retrievable historical chunks if the rebuild is switched in without a content-level comparison.
- Retrieval ranking changes from altered chunk boundaries and embeddings, even where subject matter is unchanged.
- Cross-crop recall changes because current filtering removes and reindexes chunks.
- Duplicate or stale records if a new collection is merged rather than versioned.
- Citation/page behavior changes when chunk boundaries move.
- OCR output may introduce low-quality or contaminated text for the scanned cotton leaflet.
- The current builder's clear-first behavior creates an avoidable rollback risk.

## Protection statement

- No ChromaDB upsert, delete, clear, or rebuild was performed.
- No source code, dependencies, configuration, interaction database, or existing working-tree change was modified.
- Git history was inspected read-only; no checkout or reset was performed.
