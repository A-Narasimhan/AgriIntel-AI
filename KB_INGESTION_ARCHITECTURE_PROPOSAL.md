# Reproducible, Non-Destructive Knowledge Base Pipeline

Status: Design proposal only

Date: 2026-10-30

## 1. Current architecture and identified risks

### Current flow

The current ingestion path is:

1. [`scripts/build_knowledge_base.py`](./scripts/build_knowledge_base.py) scans crop directories.
2. The builder calls `vector_store.clear()`.
3. [`IngestionService.ingest_all_crops`](./app/services/ingestion_service.py) calls `ingest_pdf()` for each PDF.
4. `ingest_pdf()` opens PDFs with PyMuPDF, applies `normalize_pdf_text()`, and calls [`chunk_page_text`](./app/rag/chunker.py).
5. Chunks are normalized by [`validate_chunk_metadata`](./app/rag/metadata.py).
6. [`create_chunk_id`](./app/rag/metadata.py) hashes the chunk text with MD5 and combines the source, page, and chunk index.
7. [`EmbeddingService`](./app/services/embedding_service.py) generates normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings.
8. [`ChromaVectorStore.add_chunks`](./app/rag/vector_store.py) upserts into the global `agri_knowledge` collection.
9. Retrieval uses the same global vector-store singleton.

### Confirmed risks

- **Destructive build:** the builder clears the active collection before ingestion. A failed build can leave the active index empty or partially populated.
- **No build identity:** the collection does not record source checksums, code version, chunking policy, embedding model revision, or build timestamp.
- **Implicit configuration:** chunking and normalization behavior are imported from mutable application code and settings rather than captured as a versioned contract.
- **Global write target:** the ingestion service has no required destination argument and writes directly to the production singleton.
- **Upsert hides mistakes:** duplicate IDs can overwrite earlier records instead of failing validation.
- **Weak metadata validation:** `validate_chunk_metadata()` supplies defaults for missing fields, which can convert incomplete provenance into apparently valid records.
- **ID instability:** IDs include chunk index and text hash. Any overlap, filtering, extraction, or normalization change changes the ID.
- **No pre-write validation:** there is no complete offline validation of IDs, page ranges, source/crop consistency, duplicate content, or chunk-length distribution.
- **OCR is a skip path, not a tracked build artifact:** OCR-pending sources are skipped, but their status is not represented in a build manifest.
- **Embedding reproducibility is incomplete:** the model name is recorded in settings, but the resolved model revision, embedding dimension, library/runtime, and normalization policy are not recorded.
- **No activation/rollback protocol:** retrieval has no version pointer or atomic switch between independently built collections.
- **No evaluation gate:** a newly built collection cannot be compared against the active collection before application use.

The existing collection `agri_knowledge` containing 1,205 vectors must be treated as a protected legacy release. It must not be cleared, renamed, or used as a build workspace.

## 2. Proposed versioned ingestion architecture

### Principles

1. **Build offline, publish immutable artifacts, activate separately.**
2. **Never write to the active collection during a build.**
3. **Fail before embedding or Chroma writes when deterministic validation fails.**
4. **Capture every input and algorithm decision needed to reproduce a build.**
5. **Use explicit version identifiers rather than relying on the mutable default collection name.**
6. **Keep the legacy collection available until a replacement has passed validation and evaluation.**

### Components

#### A. Source snapshot

Create a read-only source snapshot for each build:

```text
data/kb_builds/<build_id>/
  manifest.json
  source_inventory.json
  chunks.jsonl
  validation_report.json
  evaluation_report.json
  build.log
```

The source inventory records each input path, relative filename, SHA-256 checksum, byte size, registry metadata, and extraction/OCR status. A build must use the exact files represented by this inventory.

#### B. Pure extraction and chunking stage

Split the current write-oriented ingestion code into a pure stage that returns a typed chunk record:

```text
source snapshot -> extracted page records -> chunk records -> validation
```

This stage must not import or call the global vector-store singleton. It should receive all policy values explicitly:

- extraction method and version;
- text normalization policy and replacement table;
- chunk size and overlap;
- overlap algorithm;
- minimum chunk length;
- crop-filter policy and alias table;
- metadata and ID schema versions.

The stage should be deterministic for the same source bytes, policy, code revision, and runtime dependencies.

#### C. Offline validation stage

Validate the complete chunk set before generating embeddings. Validation output is a machine-readable report and a human-readable summary. A failed validation must produce a non-publishable build status.

#### D. Embedding stage

Generate embeddings only for validated chunks. Record the resolved model identity and embedding properties. Embeddings should be generated in deterministic batches, with the batch size and normalization policy recorded. If the library or model runtime cannot guarantee bit-identical output, the manifest must state that reproducibility is content/ID deterministic while floating-point vectors may have small numerical variation.

#### E. Staging Chroma collection

Create a new collection using a versioned name such as:

```text
agri_knowledge__build_20261030T221500Z__<manifest_hash_prefix>
```

The exact collection name must be generated from the build ID and manifest hash, not reused from `agri_knowledge`. The staging collection should use the same distance metric as the approved baseline and store the manifest/build ID in collection metadata where Chroma permits it.

The existing `agri_knowledge` collection is never passed as the destination of a build.

#### F. Post-write verification

After staging writes, read the staging collection back and verify:

- count equals manifest chunk count;
- every expected ID is present exactly once;
- every stored ID is in the manifest;
- stored document text hash equals the manifest chunk hash;
- stored metadata equals the canonical manifest metadata;
- embedding dimension and count are correct;
- collection metadata identifies the intended build.

#### G. Evaluation and activation

Run retrieval and application-level benchmark queries against both:

- the protected active collection;
- the candidate staging collection.

Activation is a separate operation that updates a small version pointer, for example:

```text
data/kb_active.json
```

The pointer contains the active collection name and manifest hash. The application resolves the pointer at startup or through an explicit reload operation. The pointer update must be atomic: write a temporary file, fsync if required by the deployment platform, then replace the pointer file.

If a deployment cannot support a pointer file, use an environment/configuration value that is changed only after the staging collection is complete and evaluated. The default must remain the current `agri_knowledge` collection until approval.

## 3. Manifest schema

The manifest should be JSON, schema-versioned, immutable after publication, and stored both in the build directory and in the release metadata.

### Recommended top-level schema

```json
{
  "manifest_schema_version": "1.0",
  "build_id": "kb-20261030T221500Z-a1b2c3d4",
  "status": "validated",
  "build_timestamp_utc": "2026-10-30T16:45:00Z",
  "ingestion_code": {
    "git_commit": "12cfbb8d4d78a4dc1a31aeb4e496d021f667568a",
    "pipeline_version": "1.0.0",
    "python_version": "3.13.5",
    "pymupdf_version": "1.28.2",
    "chromadb_version": "1.5.9"
  },
  "source_registry": {
    "path": "data/knowledge_base/sources.json",
    "sha256": "<sha256-of-registry>"
  },
  "policy": {
    "extraction_method": "pymupdf_page_get_text",
    "extraction_method_version": "1",
    "text_normalization": {
      "name": "agri_pdf_glyph_normalization",
      "version": "1",
      "replacements": {
        "U+03D0": "f",
        "U+FB00": "ff",
        "U+FB01": "fi",
        "U+FB02": "fl",
        "U+FB03": "ffi",
        "U+FB04": "ffl"
      }
    },
    "chunking": {
      "algorithm": "paragraph_sentence_page_local",
      "version": "2",
      "chunk_size_chars": 1000,
      "overlap_chars": 100,
      "overlap_strategy": "sentence_boundary",
      "min_chunk_length_chars": 40,
      "page_boundary_preserved": true,
      "crop_filter_enabled": true,
      "crop_aliases_version": "1"
    },
    "id": {
      "algorithm": "source_page_index_md5_prefix",
      "version": "1",
      "hash": "md5",
      "hash_prefix_length": 8
    }
  },
  "embedding": {
    "provider": "sentence-transformers",
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "resolved_model_revision": "<resolved-model-revision>",
    "library_version": "6.1.0",
    "normalize_embeddings": true,
    "dimension": 384,
    "distance_metric": "cosine"
  },
  "sources": [
    {
      "source_id": "rice-icar-kharif-agro-advisories-2025",
      "crop": "rice",
      "filename": "rice_production_and_protection.pdf",
      "relative_path": "rice/rice_production_and_protection.pdf",
      "sha256": "<sha256-of-pdf>",
      "bytes": 15328058,
      "source_metadata": {
        "title": "ICAR Kharif Agro-Advisories for Farmers 2025",
        "institution": "ICAR",
        "year": 2025,
        "document_type": "extension_bulletin",
        "topic": "cultivation, disease_management, irrigation, sowing, weed_control"
      },
      "extraction": {
        "status": "success",
        "method": "pymupdf_page_get_text",
        "pages": 101,
        "pages_with_text": 101,
        "text_characters": 261645,
        "ocr_required": false,
        "ocr_status": "not_required"
      },
      "chunks": {
        "count": 296,
        "id_count": 296,
        "duplicate_id_count": 0
      }
    },
    {
      "source_id": "cotton-cicr-pbw-technology-leaflet",
      "crop": "cotton",
      "filename": "cotton_pbw_management_cicr.pdf",
      "relative_path": "cotton/cotton_pbw_management_cicr.pdf",
      "sha256": "<sha256-of-pdf>",
      "bytes": 315601,
      "source_metadata": {
        "title": "ICAR-CICR Pink Bollworm Technology Leaflet",
        "institution": "ICAR-CICR",
        "year": 2023,
        "document_type": "technical_bulletin",
        "topic": "pink_bollworm, pest_management"
      },
      "extraction": {
        "status": "skipped",
        "method": "pymupdf_page_get_text",
        "pages": 1,
        "pages_with_text": 0,
        "text_characters": 0,
        "ocr_required": true,
        "ocr_status": "pending"
      },
      "chunks": {
        "count": 0,
        "id_count": 0,
        "duplicate_id_count": 0
      }
    }
  ],
  "totals": {
    "source_count": 9,
    "pages": 445,
    "chunks": 1134,
    "skipped_ocr_sources": 1
  },
  "artifacts": {
    "chunk_manifest": "chunks.jsonl",
    "validation_report": "validation_report.json",
    "evaluation_report": "evaluation_report.json",
    "staging_collection": "agri_knowledge__build_20261030T221500Z__a1b2c3d4"
  },
  "manifest_sha256": "<sha256-of-canonical-manifest-with-this-field-omitted>"
}
```

### Chunk record requirements

`chunks.jsonl` should contain one canonical record per chunk:

```json
{
  "chunk_id": "rice_production_and_protection_p1_c0_7e1c8080",
  "text_sha256": "<sha256-of-utf8-text>",
  "text_length": 992,
  "text": "<chunk text>",
  "source_id": "rice-icar-kharif-agro-advisories-2025",
  "source": "rice_production_and_protection.pdf",
  "crop": "rice",
  "page": 1,
  "chunk_index": 0,
  "metadata": {
    "title": "ICAR Kharif Agro-Advisories for Farmers 2025",
    "institution": "ICAR",
    "year": 2025,
    "topic": "cultivation, disease_management, irrigation, sowing, weed_control"
  }
}
```

The text should be stored for auditability, but access to build artifacts should be controlled because the documents may be licensed or operationally sensitive.

## 4. Validation strategy

Validation should produce errors, warnings, and metrics. Errors block the build from embedding, publishing, and activation. Warnings require explicit review and a recorded disposition.

### Identity and completeness

- Recompute every chunk ID from the canonical ID policy and fail if it differs.
- Fail on duplicate chunk IDs within the candidate set.
- Fail if a source has duplicate `(source_id, page, chunk_index)` positions.
- Fail if a chunk ID is missing, blank, malformed, or duplicated in the final Chroma collection.
- Verify the manifest totals equal per-source and per-crop totals.
- Verify the post-write Chroma count equals the manifest count.

### Content

- Fail on empty or whitespace-only chunks.
- Fail on chunks below the configured minimum unless an explicit short-page exception is recorded.
- Warn on chunks exceeding `chunk_size_chars`; fail if the exception is not explained by the hard-split policy.
- Record min, max, mean, median, percentile, and under/over-threshold counts per source and crop.
- Compare distributions with the previous approved manifest using configured tolerances rather than silently accepting large changes.
- Detect exact duplicate content by `text_sha256`, reporting both same-source and cross-source duplicates. Exact duplicates may be valid in shared advisories, so policy should distinguish “allowed repeated source content” from accidental duplication.

### Provenance and metadata

- Fail if `source_id`, `source`, `crop`, `page`, `chunk_index`, title, institution, year, or topic is missing where required.
- Verify page numbers are integers in `1..source.pages`.
- Verify `source` matches the registry filename and source snapshot path.
- Verify chunk crop matches the registry crop after canonical normalization.
- Verify the source filename is not silently replaced by a fallback name.
- Verify registry metadata is copied from the build snapshot, not reread after chunking.
- Reject unsupported crops or unknown source IDs.

### Extraction and OCR

- Record all pages, including pages with zero extracted text.
- Require explicit status values: `success`, `empty`, `skipped_ocr`, or `error`.
- A source marked `requires_ocr` must not produce text chunks unless the manifest records an approved OCR artifact checksum and OCR tool/version.
- Fail if a source is missing from the registry or if a registered source file is missing from the snapshot.

### Embeddings and Chroma

- Verify embedding count equals validated chunk count.
- Verify all vectors have the declared dimension and finite numeric values.
- Verify the model name, resolved revision, normalization setting, and distance metric match the manifest.
- Read back every staged record and compare ID, text hash, and canonical metadata.
- Never use `upsert` until the complete pre-write candidate has passed validation; when writing, use a fresh staging collection and fail closed on any mismatch.

## 5. Safe build and activation workflow

### Phase 0: protect the legacy release

1. Record the active collection name, count, collection metadata, database directory checksum/inventory, and current manifest if one exists.
2. Export a read-only inventory before any candidate build.
3. Treat `agri_knowledge` as `legacy-20261030` for operational purposes, without renaming or modifying it.

### Phase 1: create a build

1. Generate a unique build ID.
2. Snapshot the source registry and source file checksums.
3. Resolve and record code commit, Python/runtime versions, package versions, model revision, and all policy values.
4. Extract and chunk into `chunks.jsonl` without touching Chroma.
5. Run all validation checks.
6. Stop on errors; do not generate embeddings or create a collection.

### Phase 2: stage and verify

1. Generate embeddings from validated chunks.
2. Create a new, build-specific collection.
3. Write only to that collection.
4. Read it back and run post-write verification.
5. Mark the manifest `validated` only if all checks pass.
6. Run retrieval, metadata, citation, and application benchmark tests against the candidate.

### Phase 3: approval and activation

1. Review the manifest and validation/evaluation reports.
2. Compare candidate metrics with the protected active release.
3. Obtain explicit approval, including the target build ID and rollback owner.
4. Atomically update `kb_active.json` or the equivalent version pointer.
5. Reload the application or restart the service using the new collection.
6. Run a smoke test for all supported crops and representative benchmark queries.
7. Record activation timestamp and operator in release metadata.

Activation must not mutate or delete the old collection. The old collection remains available until the retention policy and rollback window expire.

## 6. Rollback and recovery

### Fast rollback

1. Stop or quiesce activation if the deployment system requires it.
2. Restore the previous pointer atomically, for example from:

   ```json
   {
     "active_collection": "agri_knowledge",
     "manifest_sha256": "<legacy-or-baseline-manifest-hash>"
   }
   ```

3. Reload/restart the application.
4. Run health and retrieval smoke tests.
5. Preserve the failed candidate collection and reports for diagnosis; do not delete it during incident response.

### Recovery if a candidate build fails

- The active collection is unaffected because all writes were isolated to the candidate collection.
- If embedding or staging fails, mark the build `failed` and retain logs and validation output.
- If a source checksum changes during the build, discard the candidate as non-publishable and restart from a new source snapshot.
- If the build directory is corrupted, rebuild from the source snapshot and compare checksums before activation.
- If the active Chroma directory is damaged independently, restore it from an approved filesystem/database backup and verify against the read-only inventory and manifest.

### Retention

Retain at least:

- the active collection;
- the immediately previous collection;
- the source snapshot;
- manifest, validation, evaluation, and build logs.

Deletion of old collections must be a separate approved maintenance operation, never part of ingestion.

## 7. Implementation sequence divided into small tasks

This proposal does not implement these tasks.

1. **Define schemas and constants**
   - Add manifest, chunk-record, validation-result, and active-pointer models.
   - Define schema versions and policy identifiers.

2. **Add source snapshot/checksum utilities**
   - Hash PDFs and `sources.json`.
   - Produce a stable source inventory.
   - Fail on missing, duplicate, or changed source identities.

3. **Extract pure PDF/page processing**
   - Separate extraction and normalization from Chroma writes.
   - Return explicit page-level extraction status.

4. **Version the chunking contract**
   - Make every chunking policy explicit.
   - Preserve the selected historical or current behavior as a named algorithm version.
   - Add deterministic tests using fixed PDF/text fixtures.

5. **Implement canonical chunk records and ID validation**
   - Generate text hashes, IDs, provenance, and distributions.
   - Reject duplicates and invalid metadata before embedding.

6. **Implement manifest generation**
   - Capture source, policy, runtime, model, totals, checksums, and timestamps.
   - Canonicalize JSON before calculating the manifest hash.

7. **Implement offline validation reports**
   - Add machine-readable errors/warnings and human-readable summaries.
   - Compare candidate distributions with the approved baseline.

8. **Implement isolated staging collection writes**
   - Require an explicit collection name or build object.
   - Remove the production singleton from the build path.
   - Add read-back verification.

9. **Implement candidate evaluation**
   - Run existing retrieval tests and benchmark queries against an injected collection.
   - Add metadata/citation and all-crop smoke tests.

10. **Implement activation pointer and rollback**
    - Add atomic pointer updates, startup resolution, reload behavior, and previous-version retention.

11. **Retire destructive builder behavior**
    - Replace clear-first behavior with a command that defaults to offline validation and requires an explicit staging destination.
    - Keep any destructive maintenance command separate, privileged, and opt-in.

12. **Document operations and release gates**
    - Record approval, activation, rollback, retention, and incident procedures.

## 8. Files that would need modification in a future approved implementation

Likely application files:

- [`app/services/ingestion_service.py`](./app/services/ingestion_service.py): split pure build from persistence and require an explicit destination.
- [`app/rag/chunker.py`](./app/rag/chunker.py): formalize/version chunking behavior and expose policy parameters.
- [`app/rag/metadata.py`](./app/rag/metadata.py): define versioned canonical IDs and strict metadata validation.
- [`app/rag/vector_store.py`](./app/rag/vector_store.py): add explicit collection handles, staging creation, read-back verification, and safe retrieval by collection.
- [`app/services/embedding_service.py`](./app/services/embedding_service.py): expose resolved model metadata, dimension, and reproducibility information.
- [`app/core/config.py`](./app/core/config.py): add active collection/pointer settings only after the activation design is approved.
- [`app/services/retrieval_service.py`](./app/services/retrieval_service.py): support injected/version-selected vector stores without changing default behavior.

Likely scripts and tooling:

- [`scripts/build_knowledge_base.py`](./scripts/build_knowledge_base.py): replace destructive clear-and-build with snapshot, validate, stage, verify, and report commands.
- A new `scripts/validate_knowledge_base.py`: offline manifest and chunk validation.
- A new `scripts/activate_knowledge_base.py`: explicit atomic activation and rollback.
- A new `scripts/inspect_knowledge_base.py`: read-only collection and manifest inspection.

Likely data/test files:

- `data/kb_builds/` or a separately configured build-artifact root for manifests and reports.
- `data/kb_active.json` or an equivalent deployment-managed pointer.
- New tests under `tests/` for deterministic extraction, chunking, IDs, manifest validation, staging isolation, activation, and rollback.
- `README.md` and operational documentation for the build and release workflow.

No file above should be modified until the proposal is explicitly approved. In particular, the existing `agri_knowledge` collection, its Chroma directory, and the previous audit artifacts remain untouched.

## Current-state protection statement

- This design investigation was read-only.
- No source code, dependencies, configuration, ChromaDB collection, or prior audit artifact was modified.
- The existing 1,205-vector `agri_knowledge` collection remains the active and recoverable baseline.
- The existing working-tree changes were preserved.
