# AgriIntel advisory quality review — findings

- Run timestamp: `2026-12-17T16:44:38.937432+00:00`
- Execution mode: `configured_provider`
- Configured provider: `groq`
- Groq credential present: `True`
- Local knowledge-base vectors: `4303`
- Executed successfully: 5/5
- Groq responses accepted after grounding: 0
- Groq responses rejected by the evidence guard: 0
- Groq/API transport failures observed in logs: 2
- Multi-intent deterministic bypasses: 0
- Weather service calls: 0
- Weather network requests attempted: 0
- Weather results available: 0

> The dataset contains query-design expectations, not verified relevance labels. Automated signals below identify cases for review; they are not human-verified accuracy claims.

## Provider outcomes and execution failures

- **COTTON-04** — `What fertiliser is recommened for cotton when flowering begins?` — Groq unavailable; using grounded offline fallback: Groq quota or rate limit exceeded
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

Retrieval returned candidates, but evidence validation marked the answer insufficient; inspect the saved passages and rejection reasons before calling this irrelevant retrieval or a validation defect.
- **RICE-04** — `What nutrients does rice need at tillering, and what signs suggest nitrogen deficiency?` (intent=['nutrient_management'], status=insufficient, passages=rice_production_and_protection.pdf p.31, rice_production_and_protection.pdf p.88, rice_production_and_protection.pdf p.66, recommendations=0).
- **GROUNDNUT-04** — `What fertilizer should groundnut get at flowering, especially calcium or gypsum?` (intent=['nutrient_management'], status=insufficient, passages=groundnut_production_technologies_iigr.pdf p.12, groundnut_production_technologies_iigr.pdf p.23, groundnut_production_technologies_iigr.pdf p.23, recommendations=0).
- **SOYBEAN-04** — `What nutrients are recommended for soybean during flowering, or should I get a soil test first?` (intent=['nutrient_management'], status=insufficient, passages=soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory.pdf p.21, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, recommendations=0).

## Potential under-recommendation review cases

- None flagged.

## Supported evidence with no structured action

- None flagged.

## Per-query review matrix

| ID | Crop | Detected intent(s) | Stage | Evidence | Sources/pages | Actions | Weather call | Relevance / detail / safety |
|---|---|---|---|---|---|---:|---|---|
| RICE-04 | rice | nutrient_management | vegetative | insufficient | rice_production_and_protection.pdf p.31, rice_production_and_protection.pdf p.88, ... | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-04 | cotton | nutrient_management | flowering / reproductive | supported | cotton_production_and_protection.pdf p.21, cotton_production_and_protection.pdf p.... | 1 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-04 | maize | nutrient_management | vegetative | supported | maize_production_and_protection.pdf p.71, maize_production_and_protection.pdf p.57... | 1 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-04 | groundnut | nutrient_management | flowering / reproductive | insufficient | groundnut_production_technologies_iigr.pdf p.12, groundnut_production_technologies... | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-04 | soybean | nutrient_management | flowering / reproductive | insufficient | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory... | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |

No Recall@5, MRR, human relevance accuracy, or expert safety score is calculated. Per-query advisory text, passages, ranks, provider logs, weather observations, and recommendation traceability checks are in `final_stage_verify_results.jsonl`.
