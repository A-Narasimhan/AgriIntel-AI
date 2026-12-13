# Multi-Crop Advisory Pipeline Diagnostic Report

**Date:** 2026-11-30  
**Scope:** Live retrieval and advisory diagnosis for rice, cotton, maize, groundnut and soybean.

## Method

Five representative disease/pest queries were executed through the actual
query-understanding, semantic retrieval, lexical retrieval, RRF fusion,
crop/intent filtering, regional applicability, evidence-validation and offline
grounded-synthesis pipeline. The diagnostic script is
`scripts/diagnose_multicrop_advisory.py`, and the complete machine-readable
output is `diagnostics/multicrop_diagnostic.json`.

No knowledge-base documents or source registry entries were modified.

## Before/After Query Results

| Crop | Query | Before | After |
|---|---|---|---|
| Rice | How can blast disease be managed in rice? | Relevant ICAR passage retrieved and a grounded answer was produced. | Grounded result retained: blast treatment was supported on page 44. |
| Cotton | How should whitefly be monitored and managed in cotton? | Relevant cotton passage retrieved and pest evidence was supported. | Grounded result retained with a cotton and whitefly source passage. |
| Maize | How can fall armyworm damage be identified and managed in maize? | Relevant maize passages retrieved and pest evidence was supported. | Grounded result retained with fall armyworm source passages. |
| Groundnut | What causes Tikka leaf spot in groundnut and how is it controlled? | Relevant page-3, 25 and 32 passages were retrieved, but the LLM evidence/sanitizer path discarded them or replaced exact seed-treatment evidence with a generic insufficiency caution. | Relevant Tikka/leaf-spot evidence is validated and exact source-backed Thiram 4.5 g/kg seed-treatment text is preserved without relaxing chemical checks. |
| Soybean | How should semiloopers and defoliating caterpillars be managed in soybean? | No filtered passage was returned because semilooper/defoliator aliases were absent from named-pest extraction and the retrieval gate required an exact alias match. | The query resolves as `pest` and page 24 plus a second page-3 passage are retrieved and supported using narrow soybean defoliator/semilooper aliases. |

## Retrieval Findings

### Rice

- Detected crop: rice
- Primary intent: disease
- Relevant sources: `rice_production_and_protection.pdf`
- Relevant page: 44
- Example passage: "To control blast disease in paddy, treat the seeds with Tricyclazole @ 2 g/kg and spray Propiconazole 25 EC @ 500 ml/ha."
- Classification: Relevant evidence existed. The live result was functional and was not caused by missing information or failed retrieval.

### Cotton

- Detected crop: cotton
- Primary intent: pest
- Relevant source: `cotton_production_and_protection.pdf`
- Relevant page: 22
- Example passage: "Sowing of okra as a trap crop in cotton ... for whitefly monitoring and management."
- Classification: Relevant evidence exists. Live retrieval and evidence coverage succeeded.

### Maize

- Detected crop: maize
- Primary intent: pest
- Relevant sources: `maize_production_and_protection.pdf`
- Retrieved pages: 35, 10, 49 and 37
- Classification: Relevant evidence exists. Live retrieval and evidence coverage succeeded.

### Groundnut

- Detected crop: groundnut
- Primary intent: disease
- Relevant sources:
  - `groundnut_production_guide.pdf`, pages 3, 25 and 32
  - `groundnut_protection_technologies_iigr.pdf`, page 25
- Verified passage: "Integrated disease management: Seed treatment with Thiram at the rate of 4.5g per kg of seed will control fungal diseases like Leaf Blight, Leaf Spot..."
- Root cause:
  1. The source had exact Tikka/leaf-spot evidence and a valid seed-treatment dose.
  2. Generic chemical-detail validation did not recognize this exact seed-treatment representation without a formulation code.
  3. The final sanitizer could replace a source-backed groundnut Tikka seed-treatment dose because it compared formatting fragments too broadly.
- Classification: Overly restrictive evidence/chemical validation plus a final sanitizer mismatch. It was not missing knowledge-base information.
- Corrective scope: Add narrow groundnut-Tikka seed-treatment support and normalize source matching around Thiram plus 4.5 g/kg. The general abstention logic remains unchanged.

### Soybean

- Detected crop: soybean
- Primary intent: pest
- Relevant source: `soybean_management_advisory.pdf`
- Relevant pages: 24 and 3
- Verified passage: "Defoliators (Green semilooper, Tobacco caterpillar and gram pod borer) ... Spinetoram 12 SC @ 450 ml per ha."
- Root cause: semilooper, semiloopers, defoliator and defoliating-caterpillar aliases were not represented consistently in named-pest extraction and evidence matching.
- Classification: Incorrect named-pest detection/matching and poor post-detection filtering.
- Corrective scope: Add a soybean-pest-specific alias normalization and a narrow defoliator/semilooper evidence branch.

## Code Changes

Changed files:

- `app/services/query_service.py`: recognizes semilooper, defoliator and tobacco-caterpillar terms as pest intent.
- `app/services/retrieval_service.py`: adds soybean semilooper/defoliator alias normalization and named-pest matching.
- `app/services/llm_service.py`: adds soybean semilooper/defoliator applicability matching and a narrow source-backed groundnut Tikka seed-treatment preservation exception.
- `tests/test_multicrop_diagnostic_regression.py`: adds groundnut Tikka and soybean defoliator regressions.
- `scripts/diagnose_multicrop_advisory.py`: executes and records live ranked, filtered and final-advisory results.

No evidence-validation rule was weakened generally. Chemical doses remain withheld unless the matching source proves the crop, target disease/pest, product, quantity and application context. A source-backed groundnut Tikka seed-treatment is now recognized without changing the broader safety gate.

## Final Live State

Representative live diagnostic results:

- Rice: supported; page 44 ICAR evidence.
- Cotton: supported; page 22 ICAR evidence.
- Maize: supported; pages 35, 10, 49 and 37.
- Groundnut: supported; pages 3, 25 and 32 plus page 25 of the protection bulletin.
- Soybean: supported; pages 24 and 3.

Groundnut's live advisory includes the exact source-backed Thiram 4.5 g/kg seed-treatment passage. For incomplete alternatives, the message still states that the evidence is insufficient and does not provide an actionable dose.

## Test Results

- Focused retrieval/advisory suite: 121 passed.
- Multicrop diagnostic regression file: 3 passed.
- Complete backend suite after correction: 185 passed, 1 warning.

The pass counts validate software behavior and regression coverage. They do not establish agronomic correctness or field effectiveness.

## Remaining Limitations

- Human agronomic review of the source passages remains incomplete.
- Retrieval annotations and comparative metrics remain unmeasured.
- Groundnut regional applicability must be confirmed for a specific state or district.
- Cotton and soybean exact dose guidance may contain OCR or source formatting artifacts that require expert review.
- Weather data is live external context and may vary by location/API availability.
- Field validation, farmer adoption, yield and water-savings impact are not measured.
