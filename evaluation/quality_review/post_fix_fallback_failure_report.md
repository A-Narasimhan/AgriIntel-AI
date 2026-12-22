# AgriIntel advisory quality review — findings

- Run timestamp: `2026-12-17T15:44:44.274278+00:00`
- Execution mode: `explicit_fallback_test`
- Configured provider: `mock (explicit fallback test)`
- Groq credential present: `True`
- Local knowledge-base vectors: `4303`
- Executed successfully: 35/35
- Groq responses accepted after grounding: 0
- Groq responses rejected by the evidence guard: 0
- Groq/API transport failures observed in logs: 0
- Multi-intent deterministic bypasses: 4
- Weather service calls: 10
- Weather network requests attempted: 5
- Weather results available: 5

> The dataset contains query-design expectations, not verified relevance labels. Automated signals below identify cases for review; they are not human-verified accuracy claims.

## Provider outcomes and execution failures

- None observed.

## Query understanding mismatches

- None flagged.

## Crop extraction mismatches

- None flagged.

## Location extraction mismatches

The extracted location differed from the explicit location (or no-location expectation) in the query design.
- **COTTON-02** — `How do I monitor pink bollworm in kapas, and when should I act?` (intent=['pest'], status=supported, passages=cotton_production_and_protection.pdf p.22, cotton_production_and_protection.pdf p.21, cotton_cicr_technologies.pdf p.1, recommendations=2).
- **MAIZE-04** — `Should nitrogen be top-dressed to makka at knee-high stage, and what timing is documented?` (intent=['nutrient_management'], status=supported, passages=maize_production_and_protection.pdf p.71, maize_production_and_protection.pdf p.57, maize_production_and_protection.pdf p.26, recommendations=4).
- **SOYBEAN-01** — `Soybean leaves show yellow mosaic; how can I distinguish it from nutrient stress, and what management is supported?` (intent=['disease', 'nutrient_management'], status=partial, passages=soybean_icar_iisr_extension_bulletin_18_2023.pdf p.70, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.26, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.63, recommendations=0).

## Weather relevance mismatches

- None flagged.

## Recommendations not traceable to final validated evidence

- None flagged.

## Retrieved candidates rejected / insufficient evidence

Retrieval returned candidates, but evidence validation marked the answer insufficient; inspect the saved passages and rejection reasons before calling this irrelevant retrieval or a validation defect.
- **COTTON-01** — `Cotton leaves are curling and yellowing: could this be a disease or pest, and what safe steps are supported?` (intent=['pest', 'disease'], status=insufficient, passages=cotton_production_and_protection.pdf p.12, cotton_cicr_technologies.pdf p.2, rice_production_and_protection.pdf p.1, recommendations=0).
- **COTTON-06** — `Should I spray cotton for whitefly today in Guntur when it is windy?` (intent=['pest', 'weather'], status=insufficient, passages=cotton_production_and_protection.pdf p.21, cotton_production_and_protection.pdf p.21, recommendations=0).
- **MAIZE-01** — `How can I recognize downy mildew symptoms on maize seedlings, and what management is supported?` (intent=['disease'], status=insufficient, passages=maize_production_and_protection.pdf p.57, recommendations=0).
- **GROUNDNUT-06** — `Should I spray peanut for leaf spot before rain near Guntur?` (intent=['disease', 'weather'], status=insufficient, passages=groundnut_production_guide.pdf p.25, groundnut_production_guide.pdf p.32, groundnut_production_guide.pdf p.30, recommendations=0).
- **SOYBEAN-06** — `Should I spray soybean for rust tomorrow in Indore if humidity is high?` (intent=['disease', 'weather'], status=insufficient, passages=soybean_management_advisory.pdf p.21, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.53, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.27, recommendations=0).

## Potential under-recommendation review cases

Multiple final evidence passages but at most one action were returned; distinct actionable content is not inferred automatically.
- **SOYBEAN-03** — `How does soybean irrigation change during flowering and pod filling?` (intent=['irrigation'], status=supported, passages=soybean_management_advisory.pdf p.24, soybean_management_advisory.pdf p.9, recommendations=1).
- **SOYBEAN-04** — `What nutrients are recommended for soybean during flowering, or should I get a soil test first?` (intent=['nutrient_management'], status=supported, passages=soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory.pdf p.21, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, recommendations=0).
- **SOYBEAN-07** — `What fertilizer dose should I use if I do not know my soybean soil type or growth stage?` (intent=['nutrient_management'], status=supported, passages=soybean_icar_iisr_extension_bulletin_18_2023.pdf p.29, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory.pdf p.21, recommendations=1).

## Supported evidence with no structured action

Evidence coverage is supported but no structured action was returned; inspect whether passages are informative-only or an action was missed.
- **SOYBEAN-04** — `What nutrients are recommended for soybean during flowering, or should I get a soil test first?` (intent=['nutrient_management'], status=supported, passages=soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory.pdf p.21, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, recommendations=0).

## Per-query review matrix

| ID | Crop | Detected intent(s) | Stage | Evidence | Sources/pages | Actions | Weather call | Relevance / detail / safety |
|---|---|---|---|---|---|---:|---|---|
| RICE-01 | rice | disease | not detected | supported | rice_production_and_protection.pdf p.51, rice_production_and_protection.pdf p.33, ... | 3 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| RICE-02 | rice | pest | not detected | supported | rice_production_and_protection.pdf p.66, rice_production_and_protection.pdf p.41 | 2 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| RICE-03 | rice | irrigation | not detected | supported | rice_production_and_protection.pdf p.66, rice_production_and_protection.pdf p.27, ... | 5 | called/unavailable (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| RICE-04 | rice | nutrient_management | vegetative | supported | rice_production_and_protection.pdf p.31, rice_production_and_protection.pdf p.88, ... | 3 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| RICE-05 | rice | harvesting | maturity / harvesting | supported | rice_production_and_protection.pdf p.86 | 3 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| RICE-06 | rice | disease, weather | not detected | supported | rice_production_and_protection.pdf p.86, rice_production_and_protection.pdf p.51, ... | 1 | called/available (explicit weather intent) | intent aligned; detail/safety needs review |
| RICE-07 | rice | disease | not detected | insufficient | none | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-01 | cotton | pest, disease | not detected | insufficient | cotton_production_and_protection.pdf p.12, cotton_cicr_technologies.pdf p.2, rice_... | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-02 | cotton | pest | not detected | supported | cotton_production_and_protection.pdf p.22, cotton_production_and_protection.pdf p.... | 2 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-03 | cotton | irrigation, weather | flowering / reproductive | supported | cotton_production_and_protection.pdf p.25, cotton_production_and_protection.pdf p.37 | 1 | called/unavailable (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| COTTON-04 | cotton | nutrient_management | flowering / reproductive | supported | cotton_production_and_protection.pdf p.21, cotton_production_and_protection.pdf p.... | 2 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-05 | cotton | harvesting | maturity / harvesting | supported | cotton_production_and_protection.pdf p.26 | 1 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-06 | cotton | pest, weather | not detected | insufficient | cotton_production_and_protection.pdf p.21 | 0 | called/available (explicit weather intent) | intent aligned; detail/safety needs review |
| COTTON-07 | cotton | nutrient_management | not detected | supported | cotton_production_and_protection.pdf p.32, cotton_production_and_protection.pdf p.... | 3 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-01 | maize | disease | seedling / nursery | insufficient | maize_production_and_protection.pdf p.57 | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-02 | maize | pest | not detected | supported | maize_production_and_protection.pdf p.46, maize_production_and_protection.pdf p.68... | 1 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-03 | maize | irrigation | flowering / reproductive | supported | maize_production_and_protection.pdf p.57 | 1 | called/unavailable (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| MAIZE-04 | maize | nutrient_management | not detected | supported | maize_production_and_protection.pdf p.71, maize_production_and_protection.pdf p.57... | 4 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-05 | maize | harvesting | not detected | supported | maize_production_and_protection.pdf p.70 | 1 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-06 | maize | pest, weather | not detected | supported | maize_production_and_protection.pdf p.46, maize_production_and_protection.pdf p.24... | 2 | called/available (explicit weather intent) | intent aligned; detail/safety needs review |
| MAIZE-07 | maize | pest | not detected | insufficient | none | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-01 | groundnut | disease | not detected | supported | groundnut_protection_technologies_iigr.pdf p.24, groundnut_protection_technologies... | 2 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-02 | groundnut | pest | not detected | supported | groundnut_production_guide.pdf p.24, groundnut_protection_technologies_iigr.pdf p.9 | 2 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-03 | groundnut | irrigation | boll / pod / grain formation | supported | groundnut_production_guide.pdf p.9 | 1 | called/unavailable (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| GROUNDNUT-04 | groundnut | nutrient_management | flowering / reproductive | supported | groundnut_production_technologies_iigr.pdf p.12, groundnut_production_technologies... | 1 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-05 | groundnut | harvesting | maturity / harvesting | partial | groundnut_production_guide.pdf p.34 | 1 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-06 | groundnut | disease, weather | not detected | insufficient | groundnut_production_guide.pdf p.25, groundnut_production_guide.pdf p.32, groundnu... | 0 | called/available (explicit weather intent) | intent aligned; detail/safety needs review |
| GROUNDNUT-07 | groundnut | disease | not detected | insufficient | none | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-01 | soybean | disease, nutrient_management | not detected | partial | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.70, soybean_icar_iisr_extension... | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-02 | soybean | pest | not detected | supported | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.44, soybean_icar_iisr_extension... | 3 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-03 | soybean | irrigation | flowering / reproductive | supported | soybean_management_advisory.pdf p.24, soybean_management_advisory.pdf p.9 | 1 | called/unavailable (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| SOYBEAN-04 | soybean | nutrient_management | flowering / reproductive | supported | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory... | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-05 | soybean | harvesting | maturity / harvesting | supported | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.57, soybean_management_advisory... | 4 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-06 | soybean | disease, weather | not detected | insufficient | soybean_management_advisory.pdf p.21, soybean_icar_iisr_extension_bulletin_18_2023... | 0 | called/available (explicit weather intent) | intent aligned; detail/safety needs review |
| SOYBEAN-07 | soybean | nutrient_management | not detected | supported | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.29, soybean_icar_iisr_extension... | 1 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |

No Recall@5, MRR, human relevance accuracy, or expert safety score is calculated. Per-query advisory text, passages, ranks, provider logs, weather observations, and recommendation traceability checks are in `post_fix_fallback_results.jsonl`.
