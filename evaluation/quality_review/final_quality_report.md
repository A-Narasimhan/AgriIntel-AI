# Final AgriIntel advisory quality review

## Execution

- The configured-provider full run exercised 35 queries (7 per crop) against the API, local knowledge base (4,303 vectors), configured Groq provider, and weather service. All 35 completed without execution exceptions.
- The full configured-provider and explicit-fallback runs are preserved snapshots from before the last targeted location/stage corrections. The affected queries were rerun afterward; use those follow-up records for their current behavior.
- Groq responses accepted after evidence grounding: 0. Fourteen responses were rejected by the grounding guard and nine requests hit Groq quota/rate limits: `GROUNDNUT-02` through `GROUNDNUT-05`, and `SOYBEAN-02` through `SOYBEAN-05` plus `SOYBEAN-07`. Four multi-intent requests used deterministic synthesis without a provider call.
- The full explicit fallback run also completed all 35 queries without execution exceptions. It produced no untraceable recommendations.
- Weather was requested for 10 relevant queries. Five queries had no location and safely received unavailable weather context without a network lookup; five explicit-location lookups returned live weather. No weather-relevance mismatches were flagged.
- Follow-up runs used the configured-provider API for the cases affected by the final parser and evidence-validation changes. Their records are in `post_fix_verify_results.jsonl`, `final_verify2_results.jsonl`, and `final_stage_verify_results.jsonl`. The initial full-run output is preserved separately and its earlier location flags are not current.

## Demonstrated fixes

- `COTTON-04`: recognizes the spelling variant "fertiliser" and now returns the retrieved flowering-specific cotton foliar recommendation from `cotton_production_and_protection.pdf`, page 21.
- `MAIZE-04`: recognizes "knee-high" as a vegetative stage and retains the documented nitrogen split timing at knee stage from `maize_production_and_protection.pdf`, page 71. Unstaged fertilizer evidence is rejected for this stage-specific query.
- `RICE-05`: rejects unrelated green-fruit harvest text and returns the rice panicle harvest, threshing-moisture, and drying/storage actions supported by `rice_production_and_protection.pdf`, page 86.
- `GROUNDNUT-05`: no longer treats a general planting/harvest calendar as evidence of pod maturity or post-harvest storage. It returns a safe insufficient-evidence response.
- False locations from `COTTON-02` ("kapas"), `MAIZE-04` ("knee-high stage"), and `SOYBEAN-01` ("nutrient stress") are no longer extracted as places.

## Remaining issues

- Groq quota/rate-limit failures remain an external provider blocker. Safe grounded fallback handled them; no keys or credential values were included in results.
- `COTTON-01`, `COTTON-06`, `MAIZE-01`, `GROUNDNUT-06`, and `SOYBEAN-06` still abstain because retrieved material does not pass the full disease/pest/safety validation for each query. Pesticide checks were not loosened.
- Stage-specific nutrient queries `RICE-04`, `GROUNDNUT-04`, and `SOYBEAN-04` safely abstain where retrieved evidence did not match the requested stage. The relevant results are in `final_stage_verify_results.jsonl`.
- Query-design expectations are not human-verified evidence labels. No accuracy, Recall@5, or MRR claim is made.

## Verification

- Backend: `pytest -q` - **340 passed**, one Starlette deprecation warning.
- Frontend: `npm --prefix frontend run build` — **passed**.
- Python syntax check for the changed services, tests, and evaluator — **passed**.
- No commit or push was made.

## Reproduction

Run the configured-provider benchmark:

```powershell
python evaluation\quality_review\run_quality_review.py --output-prefix final_
```

Run the explicit offline-fallback comparison separately:

```powershell
python evaluation\quality_review\run_quality_review.py --fallback-only --output-prefix final_
```
