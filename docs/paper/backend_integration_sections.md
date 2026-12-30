# IEEE Draft Sections — Backend, Integration & Guardrails

**Status:** Working draft (Backend & Integration Lead)  
**Verified code baseline:** `integration/kb-audit-hybrid-retrieval` (`ea6427a`)  
**Note:** Replace `[TBD: ...]` placeholders only after Day 6 frozen-commit measurements are complete.

---

## I. System Architecture

AgriIntel AI is implemented as a modular FastAPI backend orchestrating query understanding, hybrid agricultural retrieval, intent-aware weather integration, evidence-grounded advisory generation, and persistent interaction logging. The backend serves five supported crops (`rice`, `cotton`, `maize`, `groundnut`, and `soybean`) through a REST API centered on `POST /advisory`.

Each incoming `AdvisoryRequest` passes through six sequential stages:

```mermaid
flowchart LR
    A["Request (POST /advisory)"] --> B["_resolve_cv_hints"]
    B --> C["Hybrid RRF Retrieval"]
    C --> D["Evidence Gate"]
    D --> E["Groq / Offline Fallback + Trace"]
```

1. **Query Understanding and Input Guardrails:** `QueryUnderstandingService` normalizes spelling variants and extracts the target crop, agricultural intents, growth stage, location, and named pest/disease terms. Requests that reference unsupported crops, mix multiple supported crops, conflict between the explicit crop selector and the query text, or lack an identifiable crop are rejected with `HTTP 400`. An optional, guarded `cv_context` hook accepts image-derived hints (`crop`, `growth_stage`, `detected_issue`, `intent`, `confidence`, `fallback_to_text`) only when `fallback_to_text` is `false` and `confidence >= 0.60`, without overriding explicit farmer inputs.
2. **Hybrid Retrieval:** Dense vector search uses normalized `all-MiniLM-L6-v2` embeddings over a persistent ChromaDB HNSW cosine collection (`metadata={"hnsw:space": "cosine"}`). Lexical search runs BM25 scoring over indexed chunks. Ranked candidate lists are combined using Reciprocal Rank Fusion (RRF, $k=60$), followed by crop-context checks, intent-specific filtering, deduplication, and diversity selection.
3. **Intent-Aware Weather Policy:** `evaluate_weather_policy` triggers Open-Meteo geocoding and 3-day forecasting only when weather is agronomically relevant (e.g., irrigation, weather, or spraying/harvesting under weather conditions). Non-weather queries skip external weather fetches explicitly, recording `weather_policy` and `weather_reason`.
4. **Grounded Advisory Generation:** When a remote LLM provider (e.g., Groq) is configured, the prompt is constructed exclusively from validated evidence excerpts. If the provider is unavailable or fails post-generation claim/citation verification, the service falls back to deterministic offline synthesis over the validated passages.
5. **Structured Irrigation Decision Support:** When `irrigation` is present in the detected intents, `irrigation_decision_service` evaluates explicit agronomic and weather rules and attaches an `IrrigationDecisionResponse` with an explicit notice that soil moisture is not measured without sensors.
6. **Interaction Dataset Logging:** Each advisory is assigned a UUID and UTC timestamp and persisted in SQLite (`data/interactions.db`). Authenticated farmer interactions are privately scoped; public interactions can be inspected and exported via `GET /interactions` and `GET /interactions/export` in JSONL and CSV formats.

---

## II. Evidence Verification & Guardrails

To prevent unsupported agronomic advice and fabricated chemical dosages, AgriIntel AI applies multi-stage deterministic validation before returning an advisory:

- **Crop and Section Isolation:** Metadata normalization and crop-context verification reject chunks with conflicting crop headings, conflicting crop-specific growth-stage cues, or explicit non-target crop mentions.
- **Intent Coverage and Abstention:** `llm_service.intent_coverage` partitions requested intents into `supported_intents` and `unsupported_intents`, deriving `evidence_status` (`supported`, `partial`, or `insufficient`), `advisory_state` (`evidence_supported`, `limited_evidence_precaution`, or `no_safe_recommendation`), and `evidence_grounded` (set to `true` only when all requested intents are supported).
- **Preservation of Disease-Specific Evidence:** On the consolidated `integration/kb-audit-hybrid-retrieval` branch, the Soybean Yellow Mosaic Virus (YMV) retrieval path preserves access to Page 52 of `soybean_icar_iisr_extension_bulletin_18_2023.pdf` along with the existing `intent_filter` bypass for that integration baseline.
- **Chemical-Dose Safety Checks:** Chemical recommendations involving pests, diseases, or quantified volume/seed rates are split into individual claims and accepted only when a single crop-matched passage supports the target issue, product/formulation, dosage, and application method. Incomplete claims are withheld rather than inferred.
- **Provider Output Verification:** Remote LLM outputs are segmented into checkable claims and validated against the exact source excerpts supplied in the prompt (`_provider_response_diagnostics`). Any rejected claim or mismatched citation triggers fallback to deterministic offline synthesis, and the rejection counts (`rejected_claims_count`, `citation_rejections_count`) are recorded in `retrieval_trace.advisory_generation`.

---

## III. Experimental Setup

System evaluation targets the frozen commit baseline on `integration/kb-audit-hybrid-retrieval` across all five supported crops (`rice`, `cotton`, `maize`, `groundnut`, and `soybean`). End-to-end advisory evaluation is executed via `scripts/eval_advisory_system.py` against `POST /advisory` using FastAPI `TestClient`, logging per-query `crop`, `intent`, `crop_stage`, `status_code`, `evidence_grounded`, `evidence_status`, `source_pages`, `rejected_claims_count`, `citation_rejections_count`, `latency_ms`, and `error` to CSV and JSONL files.

Two execution modes are compared without altering retrieval or validation rules:

1. **Offline Deterministic Mode (`--mode offline`):** Forces `llm_provider="mock"` to isolate retrieval, evidence validation, and deterministic synthesis behavior with zero external LLM calls.
2. **Guarded LLM Mode (`--mode groq-guarded`):** Invokes the configured remote LLM provider behind prompt scoping and post-generation claim/citation verification, falling back automatically when claims fail grounding or provider limits are reached.

Database writes are suppressed by default during evaluation runs so logged production/demo interactions remain uncontaminated.

| Metric | Offline Deterministic (*Pre-Freeze Baseline, 5-crop smoke set*) | Guarded LLM |
|---|---|---|
| Queries executed (`total`, `200 OK`) | `5` | `[TBD: Day 6 frozen commit]` |
| `grounded_rate` (`evidence_grounded == True`) | `1.0` | `[TBD: Day 6 frozen commit]` |
| `total_rejected_claims` | `0` | `[TBD: Day 6 frozen commit]` |
| `total_citation_rejections` | `0` | `[TBD: Day 6 frozen commit]` |
| `p50_latency_ms` / `p95_latency_ms` | `1828.69` / `11716.9` | `[TBD: Day 6 frozen commit]` |
| Supported / partial / insufficient counts | `5 / 0 / 0` | `[TBD: Day 6 frozen commit]` |
| Benchmark Retrieval Recall@5 / MRR@5 | `[TBD: Day 6 frozen commit]` | `[TBD: Day 6 frozen commit]` |
