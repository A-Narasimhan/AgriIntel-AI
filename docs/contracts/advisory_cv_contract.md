# AgriIntel AI — `/advisory` & CV Handoff Contract

**Status:** Frozen v1.0 (Backend & Integration Lead)  
**Branch baseline:** `integration/kb-audit-hybrid-retrieval` (`ea6427a`)  
**Scope:** API request/response contract and optional CV payload hook. No CV model code is implemented here.

---

## 1. Endpoint

`POST /advisory`  
Optional auth: `Authorization: Bearer <token>` (if omitted, interaction is logged as anonymous/public).

---

## 2. Request Schema (`AdvisoryRequest`)

Source of truth: [`app/core/schemas.py`](../../app/core/schemas.py)

| Field | Type | Required | Description |
|---|---|---|---|
| `query` | `string` (min 2 chars) | Yes | Farmer's natural-language question. |
| `crop` | `string \| null` | No | Target crop (`rice`, `cotton`, `maize`, `groundnut`, `soybean`). Inferred from `query` if omitted. |
| `location` | `string \| null` | No | City/town/district for intent-aware weather lookup (e.g., `Warangal`, `Guntur`, `Indore`). |
| `crop_stage` | `string \| null` | No | Observed growth stage (e.g., `vegetative`, `flowering`, `boll formation`). |
| `cv_context` | `CVContext \| null` | No | Optional image-analysis handoff payload defined below. |

### Optional CV Handoff Payload (`CVContext`)

| Field | Type | Default | Description |
|---|---|---|---|
| `crop` | `string \| null` | `null` | Predicted crop label from CV model. |
| `growth_stage` | `string \| null` | `null` | Predicted crop growth stage. |
| `detected_issue` | `string \| null` | `null` | Detected pest, disease, or visual symptom label. |
| `intent` | `string \| null` | `null` | Suggested advisory intent derived from the image. |
| `confidence` | `float \| null` (`0.0`–`1.0`) | `null` | Model confidence score. |
| `fallback_to_text` | `boolean` | `false` | When `true`, ignore all CV hints and run text-only. |

---

## 3. Safe Fallback & Guard Rules

1. **No image / `cv_context: null`:** Identical to the existing text-only `/advisory` flow.
2. **Explicit opt-out (`fallback_to_text: true`):** All CV fields are ignored immediately; text-only flow executes.
3. **Low or missing confidence (`confidence is null` or `< 0.60`):** CV hints are ignored; text-only flow executes.
4. **Precedence:** Explicit `request.crop`, crop named inside `request.query`, and explicit `request.crop_stage` always override CV hints.
5. **Crop scope check:** A CV `crop` hint is accepted only if it normalizes to `settings.supported_crops`.
6. **Grounding preservation:** CV payloads never bypass `intent_filter`, hybrid retrieval, Soybean YMV Page 52 grounding, evidence validation, or chemical-dose safety checks.

---

## 4. Response Schema (`AdvisoryResponse`)

| Field | Type | Description |
|---|---|---|
| `interaction_id` | `string` | Unique interaction UUID. |
| `timestamp` | `string` | UTC ISO-8601 timestamp. |
| `query` | `string` | Original farmer query. |
| `crop` | `string` | Resolved canonical crop. |
| `location` | `string \| null` | Resolved location. |
| `intent` | `string` | Primary detected intent. |
| `intents` | `string[]` | All detected intents. |
| `supported_intents` | `string[]` | Intents backed by locally applicable validated evidence. |
| `unsupported_intents` | `string[]` | Intents lacking validated evidence. |
| `evidence_status` | `"supported" \| "partial" \| "insufficient"` | Overall evidence coverage status. |
| `advisory_state` | `"evidence_supported" \| "limited_evidence_precaution" \| "no_safe_recommendation"` | User-facing state driving UI badges/banners. |
| `crop_stage` | `string \| null` | Resolved crop growth stage. |
| `weather` | `WeatherContext \| null` | Weather context with `weather_policy`, `spray_suitability`, and disclaimers. |
| `weather_included` | `boolean` | `true` only when weather policy fetched live weather and it succeeded. |
| `weather_policy` | `"included" \| "skipped_not_relevant" \| "location_missing" \| "unavailable" \| null` | Policy decision for weather lookup. |
| `weather_reason` | `string \| null` | Human-readable weather policy rationale. |
| `irrigation_decision` | `IrrigationDecisionResponse \| null` | Structured irrigation decision support when `irrigation` intent applies. |
| `advisory` | `string` | Grounded advisory text or safe abstention message. |
| `recommendations` | `ActionableRecommendation[]` | Individually validated actionable excerpts with citations. |
| `sources` | `SourceReference[]` | Citations (`source_id`, `title`, `crop`, `page`, `excerpt`, `regional_scope`). |
| `retrieval_trace` | `RetrievalAlgorithmTrace \| null` | Stage-level retrieval, evidence validation, and generation trace (`rejected_claims_count`, `citation_rejections_count`). |
| `evidence_grounded` | `boolean` | `true` only when all requested intents are supported by validated evidence. |

---

## 5. Error Responses

- `HTTP 400`: Unsupported crop (explicit or in query), multiple supported crops in one query, crop conflict between `request.crop` and query text, or missing identifiable crop.
- `HTTP 422`: Schema validation failure (e.g., `confidence` outside `[0.0, 1.0]`, `query` shorter than 2 characters).

---

## 6. Integration Notes for CV Owner

- Submit `cv_context` only after your classifier produces a normalized label and calibrated `confidence`.
- If image quality is poor or classification fails, send `{"fallback_to_text": true}` or omit `cv_context`.
- Do not call ChromaDB or LLM providers directly from the CV module; route predictions through `POST /advisory`.
