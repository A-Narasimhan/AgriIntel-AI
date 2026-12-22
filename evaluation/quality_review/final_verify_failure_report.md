# AgriIntel advisory quality review — findings

- Run timestamp: `2026-12-17T16:16:13.653093+00:00`
- Execution mode: `configured_provider`
- Configured provider: `groq`
- Groq credential present: `True`
- Local knowledge-base vectors: `4303`
- Executed successfully: 2/2
- Groq responses accepted after grounding: 0
- Groq responses rejected by the evidence guard: 1
- Groq/API transport failures observed in logs: 0
- Multi-intent deterministic bypasses: 0
- Weather service calls: 0
- Weather network requests attempted: 0
- Weather results available: 0

> The dataset contains query-design expectations, not verified relevance labels. Automated signals below identify cases for review; they are not human-verified accuracy claims.

## Provider outcomes and execution failures

- **COTTON-04** — `What fertiliser is recommened for cotton when flowering begins?` — groq response contained claims outside validated evidence; using grounded offline fallback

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
- **MAIZE-04** — `Should nitrogen be top-dressed to makka at knee-high stage, and what timing is documented?` (intent=['nutrient_management'], status=insufficient, passages=maize_production_and_protection.pdf p.71, maize_production_and_protection.pdf p.57, maize_production_and_protection.pdf p.26, recommendations=0).

## Potential under-recommendation review cases

- None flagged.

## Supported evidence with no structured action

- None flagged.

## Per-query review matrix

| ID | Crop | Detected intent(s) | Stage | Evidence | Sources/pages | Actions | Weather call | Relevance / detail / safety |
|---|---|---|---|---|---|---:|---|---|
| COTTON-04 | cotton | nutrient_management | flowering / reproductive | supported | cotton_production_and_protection.pdf p.21, cotton_production_and_protection.pdf p.... | 1 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-04 | maize | nutrient_management | vegetative | insufficient | maize_production_and_protection.pdf p.71, maize_production_and_protection.pdf p.57... | 0 | not called/unavailable (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |

No Recall@5, MRR, human relevance accuracy, or expert safety score is calculated. Per-query advisory text, passages, ranks, provider logs, weather observations, and recommendation traceability checks are in `final_verify_results.jsonl`.
