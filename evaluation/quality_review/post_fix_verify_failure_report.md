# AgriIntel advisory quality review — findings

- Run timestamp: `2026-12-17T15:56:45.209456+00:00`
- Execution mode: `configured_provider`
- Configured provider: `groq`
- Groq credential present: `True`
- Local knowledge-base vectors: `4303`
- Executed successfully: 5/5
- Groq responses accepted after grounding: 0
- Groq responses rejected by the evidence guard: 1
- Groq/API transport failures observed in logs: 2
- Multi-intent deterministic bypasses: 1
- Weather service calls: 0
- Weather network requests attempted: 0
- Weather results available: 0

> The dataset contains query-design expectations, not verified relevance labels. Automated signals below identify cases for review; they are not human-verified accuracy claims.

## Provider outcomes and execution failures

- **RICE-05** — `When are rice panicles ready to harvest, and what storage steps follow threshing?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **COTTON-02** — `How do I monitor pink bollworm in kapas, and when should I act?` — Groq unavailable; using grounded offline fallback: Groq quota or rate limit exceeded
- **MAIZE-04** — `Should nitrogen be top-dressed to makka at knee-high stage, and what timing is documented?` — Groq unavailable; using grounded offline fallback: Groq quota or rate limit exceeded

## Query understanding mismatches

- None flagged.

## Crop extraction mismatches

- None flagged.

## Location extraction mismatches

- None flagged.

## Weather relevance mismatches

- None flagged.

## Recommendations not traceable to final validated evidence

- None flagged.

## Retrieved candidates rejected / insufficient evidence

- None flagged.

## Potential under-recommendation review cases

- None flagged.

## Supported evidence with no structured action

- None flagged.

## Per-query review matrix

| ID | Crop | Detected intent(s) | Stage | Evidence | Sources/pages | Actions | Weather call | Relevance / detail / safety |
|---|---|---|---|---|---|---:|---|---|
| RICE-05 | rice | harvesting | maturity / harvesting | supported | rice_production_and_protection.pdf p.86 | 3 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-02 | cotton | pest | not detected | supported | cotton_production_and_protection.pdf p.22, cotton_production_and_protection.pdf p.... | 2 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-04 | maize | nutrient_management | not detected | supported | maize_production_and_protection.pdf p.71, maize_production_and_protection.pdf p.57... | 4 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-05 | groundnut | harvesting | maturity / harvesting | insufficient | none | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-01 | soybean | disease, nutrient_management | not detected | partial | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.70, soybean_icar_iisr_extension... | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |

No Recall@5, MRR, human relevance accuracy, or expert safety score is calculated. Per-query advisory text, passages, ranks, provider logs, weather observations, and recommendation traceability checks are in `post_fix_verify_results.jsonl`.
