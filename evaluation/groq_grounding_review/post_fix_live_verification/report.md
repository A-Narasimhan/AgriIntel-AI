# Post-fix live Groq verification

- Run: `2026-12-18T04:10:39.349143+00:00`
- Provider/model: `groq` / `openai/gpt-oss-120b`
- Executed 5/5 selected queries serially; automatic retries: 0.
- Responses received: 5; accepted: 0; rejected to fallback: 5; provider errors: 0.
- Halted after 429: `False`.
- Provider prompts contained only final validated evidence: `True`; prompt evidence exactly matched final evidence: `True`.
- At run start, the latest saved 429 showed 23 requests remaining and a reported
  request-window reset of about 17 hours. The prior token-window reset had elapsed.
  No 429 occurred during these five requests. Successful response headers are not
  persisted by the current client, so the remaining request count after the run
  is unknown.

| Query | Crop/intent | Provider result | Final evidence | Fallback |
|---|---|---|---|---|
| RICE-01 | rice / disease | rejected_fallback | rice_production_and_protection.pdf p.33, rice_production_and_protection.pdf p.44, rice_production_and_protection.pdf p.86 | Provider response contained claims outside validated evidence. |
| COTTON-04 | cotton / nutrient_management | rejected_fallback | cotton_production_and_protection.pdf p.21 | Provider response contained claims outside validated evidence. |
| MAIZE-03 | maize / irrigation | rejected_fallback | maize_production_and_protection.pdf p.57 | Provider response contained claims outside validated evidence. |
| GROUNDNUT-02 | groundnut / pest | rejected_fallback | groundnut_production_guide.pdf p.24 | Provider response contained claims outside validated evidence. |
| SOYBEAN-05 | soybean / harvesting | rejected_fallback | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.57, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.59, soybean_management_advisory.pdf p.22 | Provider response contained claims outside validated evidence. |

## Per-query claim diagnostics and evidence

See `results.jsonl` for redacted provider outputs, provider-visible evidence excerpts, final evidence passages with source/page, claim-level grounding reasons, recommendations and provider failure metadata. No API key is stored.

## Reproducible guard defect and correction

The live Cotton response was a supported paraphrase of page 21: “Foliar spray of
2% urea is recommended at the flowering stage of cotton.” The actual application
guard rejected it, although the saved-response evaluator matched it to “Foliar
sprays of 2% urea (flowering) and 2% DAP (boll stage) are advised.”

Offline replay through the actual advisory pipeline showed that the validated
evidence claim and source/page were correct, but the source-reference object
passed into the guard omitted its validated crop metadata. Since “cotton” was not
in the evidence sentence, it was treated as an unsupported content token. The
small correction adds the source crop to that reference. A regression test
confirms the Cotton paraphrase is accepted and a conflicting crop name remains
rejected.

The five live outcomes in the table above predate this crop-metadata correction.
They verify the live prompt/evidence boundary, not the corrected post-guard
acceptance behavior.

## Same-response offline replay after correction

The five redacted live provider responses above were replayed through the real
advisory/grounding path after the correction. This was **not a new provider
request** and does not count as post-correction live verification.

| Query | Guard outcome on replay | Reason if rejected |
|---|---|---|
| RICE-01 | Rejected to fallback | Unsupported/overstated claims, including symptom abstention despite retrieved evidence and added fungicide descriptors. |
| COTTON-04 | Accepted | The validated cotton flowering/urea paraphrase passes with source crop metadata. |
| MAIZE-03 | Rejected to fallback | Adds “apply now” and equates tasseling with the evidence’s flowering-stage qualifier. |
| GROUNDNUT-02 | Rejected to fallback | Adds “monitor aphid populations,” which is not stated in the validated passage. |
| SOYBEAN-05 | Rejected to fallback | Includes a cobs-harvest statement and other claim fragments that do not pass the evidence guard. |

The full claim-level guard inputs and decisions are in
`offline_replay_after_crop_metadata_fix.jsonl`; aggregate results are in
`offline_replay_summary.json`. The focused Groq test module passed **45 tests**
after the correction. The previously recorded full backend suite result is
**348 passed**; it was not rerun after this narrow metadata fix, consistent with
the request to avoid an unnecessary full-suite run.

## Limitations

- The five real calls all returned responses, with no HTTP failures or 429s, but
  they occurred before the crop-metadata correction. No post-correction live
  requests were made because the five-query live limit was reached.
- The final soybean evidence includes `soybean_management_advisory.pdf`, page 22,
  whose retrieved text says “Harvest mature cobs promptly.” The text is
  cobs-specific despite the soybean crop metadata. The provider response was
  rejected, but the deterministic fallback still includes this validated
  passage; this is a knowledge-base/retrieval relevance limitation not fixed here.
