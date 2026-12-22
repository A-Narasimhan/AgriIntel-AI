# Groq grounding review

- Post-run verification: the Groq prompt now receives only the sentence excerpts
  already accepted by the existing evidence and chemical-safety checks. The final
  regression had been caused by constructing the provider prompt from all
  retrieved chunks before the validated excerpts were assembled; the filtering
  logic was therefore not applied to the actual Groq request. Prompt construction
  now occurs after excerpt validation and uses those excerpts, while the
  deterministic fallback retains its existing retrieval inputs.
- Verification after that code fix: focused grounding/prompt tests **6 passed**;
  complete backend suite **348 passed** (one third-party deprecation warning);
  frontend production build **passed**.
- The live smoke/full-provider results below were captured before this final
  prompt-filtering correction. No post-correction provider call was made: the
  last captured 429 metadata showed 23 requests remaining with an 18h28m48s
  request reset and 1,591 tokens remaining with a 48.067s token reset. Avoiding
  another batch prevents adding rate-limit pressure. Live verification of the
  corrected prompt remains pending.
- Failure classification from captured raw outputs:
  - **Unsupported provider facts:** RICE-01 included a Tricyclazole seed-treatment
    dose that was not in the validated excerpt; COTTON-07 introduced a fertilizer
    quantity not supported by its validated evidence. The grounder rejected the
    provider response and used deterministic fallback.
  - **Supported paraphrase/formatting false negatives:** later offline assessment
    with the revised claim checker indicated that COTTON-04, RICE-03, and
    MAIZE-02 outputs could pass; this is not a live-provider acceptance result.
    Headings and citation formatting also appeared as claims in the earlier
    segmentation behavior.
  - **Source/page mismatch:** SOYBEAN-02 cited a page not present in the
    validated source references and was rejected.
  - **Prompt scope leakage:** the request was built from full retrieved chunks,
    not just the evidence excerpt accepted by validation. The RICE-01 unsupported
    seed-treatment instruction demonstrates the risk; the final code now builds
    provider prompts from validated excerpts only.
  - **Parsing:** successful live responses yielded usable `choices[0].message.content`;
    no malformed payload was observed among captured responses. Empty/malformed
    responses and provider failures are covered by mocked tests and continue to
    fall back safely.
- **Rate-limit finding:** the preserved baseline recorded 9 provider transport
  failures; the later live run recorded 5 HTTP/provider failures, including 429s.
  Captured 429s showed `retry-after` of 1–6 seconds, request-limit `100` with
  `23–28` remaining, and (in one response) token limit `8,000`, `1,591` tokens
  remaining, and token reset `48.067s`. The live error body was not persisted,
  so the precise limit dimension/account cause is unconfirmed. The service makes
  one request per query and does not automatically retry; a 30-second timeout
  uses immediate fallback and does not trigger a retry.

- Run timestamp: `2026-12-18T02:32:27.752258+00:00`
- Configured provider: `groq`
- Credential configured: `True` (value never recorded)
- Model: `openai/gpt-oss-120b`
- Endpoint: `https://api.groq.com/openai/v1/chat/completions`
- Timeout: `30.0` seconds
- Request payload: one system and one user message, temperature `0.2`, max tokens `1000`.
- Response parsing: `choices[0].message.content`; malformed or empty responses use the safe grounded fallback.
- Retry behavior: **no automatic retries**. Each query makes at most one Groq HTTP request; 429 and timeout responses fall back immediately.

## Baseline and current run

- Preserved baseline (`post_fix_summary.json`): 35/35 completed; 0 accepted, 14 grounding rejections, 9 provider transport failures.
- Current full run: 35/35 completed; 14 Groq outputs received, 1 accepted, 13 rejected by grounding, 5 HTTP/provider failures, and 0 API execution errors.
- The preserved baseline evaluation did not save raw Groq responses. Those original 14 outputs and claim-level reasons cannot be reconstructed; raw text and exact claim diagnostics below refer only to this rerun.

## Five-query real-provider smoke test

Executed: 5/5; responses received 4; grounding accepted 1; grounding rejected 3; provider HTTP failures 1.

| ID | Category | Evidence status | Groq response | Grounding | HTTP failure |
|---|---|---|---|---|---|
| RICE-01 | disease | supported | received | False | none |
| COTTON-04 | fertilizer | supported | none | not evaluated | None |
| RICE-03 | irrigation | supported | received | False | none |
| RICE-05 | harvesting | supported | received | False | none |
| MAIZE-02 | pest | supported | received | True | none |

## Current full-run claim diagnostics

### RICE-01 — Could diamond-shaped lesions on rice leaves be blast, and what management is documented?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Identification / Symptoms`; reasons: `claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Reliable supporting information was not found in the curated ICAR knowledge base linking diamond‑shaped leaf lesions to rice blast disease.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Grow blast‑resistant rice varieties and improve field drainage to reduce disease pressure. `; reasons: `claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Treatment / Management`; reasons: `claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Treat seeds with Tricyclazole at 2 g per kg seed before sowing. `; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Spray Propiconazole 25 EC at 500 ml / ha during the appropriate growth stage. `; reasons: `claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Apply fungicidal sprays at the four critical growth stages identified for blast control (specific timings are noted in the advisory). `; reasons: `claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Redacted raw response:
```text
**Identification / Symptoms**
Reliable supporting information was not found in the curated ICAR knowledge base linking diamond‑shaped leaf lesions to rice blast disease.

**Prevention**
- Grow blast‑resistant rice varieties and improve field drainage to reduce disease pressure. [Source: rice_production_and_protection.pdf, Page 86]

**Treatment / Management**
- Treat seeds with Tricyclazole at **2 g per kg seed** before sowing. [Source: rice_production_and_protection.pdf, Page 44]
- Spray Propiconazole 25 EC at **500 ml / ha** during the appropriate growth stage. [Source: rice_production_and_protection.pdf, Page 44]
- Apply fungicidal sprays at the four critical growth stages identified for blast control (specific timings are noted in the advisory). [Source: rice_production_and_protection.pdf, Page 33]
```

### RICE-02 — What should I check before controlling brown planthopper in dhan?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Verify whether the rice crop is showing “hopper‑burn” symptoms (wilting/yellowing), because planthopper damage is noticeable only at that stage. `; reasons: `claim_changes_or_omits_evidence_polarity, claim_contains_terms_not_in_a_single_validated_evidence_passage`.
- Rejected claim: `Conduct regular scouting to monitor the brown planthopper population before any control action is taken. `; reasons: `claim_changes_or_omits_evidence_polarity, claim_contains_terms_not_in_a_single_validated_evidence_passage`.
- Rejected claim: `Confirm that synthetic pyrethroid insecticides are not being used, as they can increase planthopper populations and are not recommended for rice insect‑pest control. `; reasons: `claim_changes_or_omits_evidence_polarity, claim_contains_terms_not_in_a_single_validated_evidence_passage`.
- Redacted raw response:
```text
- Verify whether the rice crop is showing “hopper‑burn” symptoms (wilting/yellowing), because planthopper damage is noticeable only at that stage. [Source: ICAR Kharif Agro‑Advisories for Farmers 2025, rice_production_and_protection.pdf, Page 66]
- Conduct regular scouting to monitor the brown planthopper population before any control action is taken. [Source: ICAR Kharif Agro‑Advisories for Farmers 2025, rice_production_and_protection.pdf, Page 66]
- Confirm that synthetic pyrethroid insecticides are not being used, as they can increase planthopper populations and are not recommended for rice insect‑pest control. [Source: ICAR Kharif Agro‑Advisories for Farmers 2025, rice_production_and_protection.pdf, Page 66]
```

### RICE-03 — How can I keep a rice field moist during dry spells without over-irrigating?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `“Keep water standing in paddy field only for 2 weeks after transplanting and thereafter apply irrigation 2 days after the ponded water has infiltrated into soil.” [Source 1: riceproductionandprotection.pdf, Page 66]`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Accepted claim: `“If irrigation is available, apply water during critical growth stages: at tillering, flowering, and grain filling.`; matched evidence: `Water Management: If irrigation is available, apply water during critical growth stages: at tillering, flowering, and grain filling.`.
- Rejected claim: `This is especially important under extended dry periods to avoid moisture stress.” [Source 3: riceproductionandprotection.pdf, Page 24]`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `“In irrigated conditions, apply first irrigation at 25 days after sowing and schedule succeeding irrigations as per monsoon rains.” [Source 2: riceproductionandprotection.pdf, Page 27]`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `“Adequate but controlled irrigation is necessary to avoid overwatering.” [Source 4: riceproductionandprotection.pdf, Page 47]`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Redacted raw response:
```text
- “Keep water standing in paddy field only for 2 weeks after transplanting and thereafter apply irrigation 2 days after the ponded water has infiltrated into soil.” [Source 1: rice_production_and_protection.pdf, Page 66]
- “If irrigation is available, apply water during critical growth stages: at tillering, flowering, and grain filling. This is especially important under extended dry periods to avoid moisture stress.” [Source 3: rice_production_and_protection.pdf, Page 24]
- “In irrigated conditions, apply first irrigation at 25 days after sowing and schedule succeeding irrigations as per monsoon rains.” [Source 2: rice_production_and_protection.pdf, Page 27]
- “Adequate but controlled irrigation is necessary to avoid overwatering.” [Source 4: rice_production_and_protection.pdf, Page 47]
```

### RICE-04 — What nutrients does rice need at tillering, and what signs suggest nitrogen deficiency?
- No raw response was captured.

### RICE-05 — When are rice panicles ready to harvest, and what storage steps follow threshing?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Harvest rice when about 80‑85 % of the grains on each panicle turn golden yellow【Source: ICAR Kharif Agro‑Advisories for Farmers 2025 (riceproductionandprotection.pdf), Page 86】.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Ensure the grain moisture content is around 20 % at the time of harvest to avoid damage during threshing【Source: ICAR Kharif Agro‑Advisories for Farmers 2025 (riceproductionandprotection.pdf), Page 86】.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence`.
- Rejected claim: `After threshing, dry the harvested paddy to 13‑14 % moisture to prevent fungal growth during storage【Source: ICAR Kharif Agro‑Advisories for Farmers 2025 (riceproductionandprotection.pdf), Page 86】.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence`.
- Redacted raw response:
```text
- Harvest rice when **about 80‑85 % of the grains on each panicle turn golden yellow**【Source: ICAR Kharif Agro‑Advisories for Farmers 2025 (rice_production_and_protection.pdf), Page 86】.
- Ensure the **grain moisture content is around 20 % at the time of harvest** to avoid damage during threshing【Source: ICAR Kharif Agro‑Advisories for Farmers 2025 (rice_production_and_protection.pdf), Page 86】.
- After threshing, **dry the harvested paddy to 13‑14 % moisture** to prevent fungal growth during storage【Source: ICAR Kharif Agro‑Advisories for Farmers 2025 (rice_production_and_protection.pdf), Page 86】.
```

### RICE-06 — Will heavy rain and high humidity in Warangal affect spraying rice for blast tomorrow?
- Provider was not called or was bypassed: `Multiple intents use isolated deterministic synthesis.`.

### RICE-07 — What disease is affecting rice? I cannot describe the symptoms yet. Should I spray something?
- No raw response was captured.

### COTTON-01 — Cotton leaves are curling and yellowing: could this be a disease or pest, and what safe steps are supported?
- No raw response was captured.

### COTTON-02 — How do I monitor pink bollworm in kapas, and when should I act?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Install 40 pheromone traps per ha for mass‑trapping of pink bollworm. [Source 1: cottonproductionandprotection.pdf, Page 22]`; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Deploy 30 yellow sticky traps and 2–3 light or pheromone traps per gin as additional monitoring tools. [Source 2: cottonproductionandprotection.pdf, Page 21]`; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `When to act`; reasons: `claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `As soon as pink bollworm individuals are captured in any of the installed traps, initiate control actions (e.g., spray 5 % NSKE at 60 days after sowing). [Source 1: cottonproductionandprotection.pdf, Page 22]`; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Redacted raw response:
```text
- Install **40 pheromone traps per ha** for mass‑trapping of pink bollworm. [Source 1: cotton_production_and_protection.pdf, Page 22]
- Deploy **30 yellow sticky traps and 2–3 light or pheromone traps per gin** as additional monitoring tools. [Source 2: cotton_production_and_protection.pdf, Page 21]

**When to act**
- As soon as pink bollworm individuals are captured in any of the installed traps, initiate control actions (e.g., spray 5 % NSKE at 60 days after sowing). [Source 1: cotton_production_and_protection.pdf, Page 22]
```

### COTTON-03 — Does cotton need irrigation during flowering if there has been no rain?
- Provider was not called or was bypassed: `Multiple intents use isolated deterministic synthesis.`.

### COTTON-04 — What fertiliser is recommened for cotton when flowering begins?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Foliar spray of 2 % urea is recommended at the flowering stage of cotton.`; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Redacted raw response:
```text
Foliar spray of 2 % urea is recommended at the flowering stage of cotton.
[Source: cotton_production_and_protection.pdf, Page 21]
```

### COTTON-05 — How can I identify mature cotton bolls and prepare picked cotton for storage?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Mature cotton bolls are described as “mature, dry bolls”  .`; reasons: `claim_changes_or_omits_evidence_polarity, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `To reduce post‑harvest losses, avoid harvesting during or immediately after rain, as this can cause boll rotting  .`; reasons: `claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Reliable supporting information was not found in the curated ICAR knowledge base for detailed steps on preparing picked cotton for storage.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_omits_a_stage_or_condition_qualifier`.
- Redacted raw response:
```text
- Mature cotton bolls are described as “mature, dry bolls” [Source: cotton_production_and_protection.pdf, Page 26].
- To reduce post‑harvest losses, avoid harvesting during or immediately after rain, as this can cause boll rotting [Source: cotton_production_and_protection.pdf, Page 26].

Reliable supporting information was not found in the curated ICAR knowledge base for detailed steps on preparing picked cotton for storage.
```

### COTTON-06 — Should I spray cotton for whitefly today in Guntur when it is windy?
- No raw response was captured.

### COTTON-07 — How much fertilizer should I use on cotton if I do not know the soil test or crop stage?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Apply a total fertilizer dose of 120 kg N : 60 kg P₂O₅ : 60 kg K₂O per hectare for rain‑fed cotton.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Split the application as follows:`; reasons: `claim_changes_or_omits_evidence_polarity, claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `• Basal dose at sowing: 40 % of the nitrogen (≈48 kg N) together with the full phosphorus (60 kg P₂O₅) and potassium (60 kg K₂O).`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `• First top‑dress: 30 % of the remaining nitrogen (≈36 kg N) at ≈30 days after sowing (DAS).`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `• Second top‑dress: the final 30 % nitrogen (≈36 kg N) at ≈60 days after sowing.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `If the preceding crop was wheat that received the recommended phosphorus dose, omit the phosphorus (DAP or SSP) application to cotton.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `In the absence of a soil test, follow the above generic split‑application schedule; adjust only if specific nutrient deficiencies (e.g., zinc) become evident.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Reliable supporting information was not found in the curated ICAR knowledge base for precise adjustments based on unknown crop stage beyond the generic schedule provided.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Redacted raw response:
```text
- Apply a total fertilizer dose of **120 kg N : 60 kg P₂O₅ : 60 kg K₂O per hectare** for rain‑fed cotton.
  *[Source: cotton_production_and_protection.pdf, Page 22]*

- Split the application as follows:
  • **Basal dose at sowing:** 40 % of the nitrogen (≈48 kg N) together with the **full phosphorus (60 kg P₂O₅) and potassium (60 kg K₂O)**.
  • **First top‑dress:** 30 % of the remaining nitrogen (≈36 kg N) at **≈30 days after sowing (DAS)**.
  • **Second top‑dress:** the final 30 % nitrogen (≈36 kg N) at **≈60 days after sowing**.
  *[Source: cotton_production_and_protection.pdf, Page 22]*

- If the preceding crop was wheat that received the recommended phosphorus dose, **omit the phosphorus (DAP or SSP) application** to cotton.
  *[Source: cotton_production_and_protection.pdf, Page 32]*

- In the absence of a soil test, follow the above generic split‑application schedule; adjust only if specific nutrient deficiencies (e.g., zinc) become evident.

*Reliable supporting information was not found in the curated ICAR knowledge base for precise adjustments based on unknown crop stage beyond the generic schedule provided.*
```

### MAIZE-01 — How can I recognize downy mildew symptoms on maize seedlings, and what management is supported?
- No raw response was captured.

### MAIZE-02 — What non-chemical steps are listed for fall armyworm in corn?
- Evidence status: `supported`; grounding accepted: `True`.
- Accepted claim: `Install pheromone traps at the rate of 12 traps / ha during the 3rd to 4th week of May. `; matched evidence: `Maize Pest Management (Fall Armyworm): Install pheromone traps at the rate of 12 traps/ha during the 3rd to 4th week of May.`.
- Redacted raw response:
```text
Install pheromone traps at the rate of 12 traps / ha during the 3rd to 4th week of May. [Source: ICAR Kharif Agro‑Advisories for Farmers 2025, maize_production_and_protection.pdf, Page 46]
```

### MAIZE-03 — After two dry weeks, how should I water maize at tasseling?
- No response body; request failed: `Groq quota or rate limit exceeded`, HTTP `429`, rate headers `{"retry-after": "6", "x-ratelimit-limit-requests": "100", "x-ratelimit-remaining-requests": "28", "x-ratelimit-reset-requests": "17h16m48s"}`. No retry was performed.

### MAIZE-04 — Should nitrogen be top-dressed to makka at knee-high stage, and what timing is documented?
- No response body; request failed: `Groq quota or rate limit exceeded`, HTTP `429`, rate headers `{"retry-after": "6", "x-ratelimit-limit-requests": "100", "x-ratelimit-remaining-requests": "28", "x-ratelimit-reset-requests": "17h16m48s"}`. No retry was performed.

### MAIZE-05 — When should maize be harvested, and what moisture or drying guidance applies afterward?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Harvest maize when the husk turns brown and the grains become hard and glossy.`; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `After harvest, dry the cobs properly before shelling and reduce grain moisture to 13‑14 % for safe storage.`; reasons: `claim_contains_terms_not_in_a_single_validated_evidence_passage`.
- Redacted raw response:
```text
- Harvest maize when the husk turns brown and the grains become hard and glossy.
- After harvest, dry the cobs properly before shelling and reduce grain moisture to 13‑14 % for safe storage.
[Source: ICAR Kharif Agro‑Advisories for Farmers 2025, maize_production_and_protection.pdf, Page 70]
```

### MAIZE-06 — Can rain and strong winds in Hyderabad make it unsafe to spray maize for armyworm this evening?
- Provider was not called or was bypassed: `Multiple intents use isolated deterministic synthesis.`.

### MAIZE-07 — What pesticide dose should I use for an unidentified pest in maize?
- No raw response was captured.

### GROUNDNUT-01 — My peanut leaves have circular spots; what is Tikka and how is it managed?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Reliable supporting information was not found in the curated ICAR knowledge base for this query.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Redacted raw response:
```text
Reliable supporting information was not found in the curated ICAR knowledge base for this query.
```

### GROUNDNUT-02 — How can aphids be monitored in groundnut without guessing pesticide doses?
- No response body; request failed: `Groq quota or rate limit exceeded`, HTTP `429`, rate headers `{"retry-after": "6", "x-ratelimit-limit-requests": "100", "x-ratelimit-remaining-requests": "26", "x-ratelimit-reset-requests": "17h45m36s"}`. No retry was performed.

### GROUNDNUT-03 — When should I irrigate mungphali during pegging if the soil is dry?
- No response body; request failed: `Groq quota or rate limit exceeded`, HTTP `429`, rate headers `{"retry-after": "6", "x-ratelimit-limit-requests": "100", "x-ratelimit-remaining-requests": "26", "x-ratelimit-reset-requests": "17h45m36s"}`. No retry was performed.

### GROUNDNUT-04 — What fertilizer should groundnut get at flowering, especially calcium or gypsum?
- No raw response was captured.

### GROUNDNUT-05 — How can I tell when groundnut pods are mature, and how should they be stored after drying?
- No raw response was captured.

### GROUNDNUT-06 — Should I spray peanut for leaf spot before rain near Guntur?
- No raw response was captured.

### GROUNDNUT-07 — Which fungicide should I use for unknown spots on peanut without a confirmed diagnosis?
- No raw response was captured.

### SOYBEAN-01 — Soybean leaves show yellow mosaic; how can I distinguish it from nutrient stress, and what management is supported?
- Provider was not called or was bypassed: `Multiple intents use isolated deterministic synthesis.`.

### SOYBEAN-02 — What should I do about girdle beetle in soya, and when should the field be checked again?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Identification / Symptoms`; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `“The infested plants / plant parts show typical drooping and drying due to girdles made by the female for egg laying.” `; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Accepted claim: `“If possible, plant trap crop like Dhaincha on the field boundaries which attract the beetle thereby protecting the soybean crop.” `; matched evidence: `If possible, plant trap crop like Dhaincha on the field boundaries which attract the beetle thereby protecting the soybean crop.`.
- Rejected claim: `Treatment / Management`; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `“Up to 30‑45 days, remove the infested plant parts from below the girdles to destroy eggs and grubs of girdle beetle.” `; reasons: `claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `“Regular scouting and monitoring helps.” `; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `“Light trap: Adult moths of most of the defoliating larvae are nocturnal, and are attracted towards light source.” `; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `When to Re‑check the Field`; reasons: `claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `The evidence advises “regular scouting and monitoring” but does not specify a fixed interval for the next check. `; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected citation: `soybean_icar_iisr_extension_bulletin_18_2023.pdf, Page 2`; reason: `source_or_page_not_in_validated_evidence`.
- Redacted raw response:
```text
**Identification / Symptoms**
- “The infested plants / plant parts show typical drooping and drying due to girdles made by the female for egg laying.” [Source: soybean_icar_iisr_extension_bulletin_18_2023.pdf, Page 2]

**Prevention**
- “If possible, plant trap crop like Dhaincha on the field boundaries which attract the beetle thereby protecting the soybean crop.” [Source: soybean_icar_iisr_extension_bulletin_18_2023.pdf, Page 44]

**Treatment / Management**
- “Up to 30‑45 days, remove the infested plant parts from below the girdles to destroy eggs and grubs of girdle beetle.” [Source: soybean_icar_iisr_extension_bulletin_18_2023.pdf, Page 45]
- “Regular scouting and monitoring helps.” [Source: soybean_icar_iisr_extension_bulletin_18_2023.pdf, Page 45]
- “Light trap: Adult moths of most of the defoliating larvae are nocturnal, and are attracted towards light source.” [Source: soybean_icar_iisr_extension_bulletin_18_2023.pdf, Page 45]

**When to Re‑check the Field**
- The evidence advises “regular scouting and monitoring” but does not specify a fixed interval for the next check. [Source: soybean_icar_iisr_extension_bulletin_18_2023.pdf, Page 45]
```

### SOYBEAN-03 — How does soybean irrigation change during flowering and pod filling?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `At the flowering and pod‑formation stage, soybean is most vulnerable to water stress; therefore 1–2 irrigations should be applied as needed  .`; reasons: `claim_numeric_values_or_units_do_not_match_evidence`.
- Rejected claim: `Irrigation is identified as a crucial practice specifically during flowering and pod development  .`; reasons: `claim_contains_terms_not_in_a_single_validated_evidence_passage, claim_numeric_values_or_units_do_not_match_evidence`.
- Redacted raw response:
```text
- At the flowering and pod‑formation stage, soybean is most vulnerable to water stress; therefore 1–2 irrigations should be applied as needed [Source: soybean_management_advisory.pdf, Page 24].
- Irrigation is identified as a crucial practice specifically during flowering and pod development [Source: soybean_management_advisory.pdf, Page 9].
```

### SOYBEAN-04 — What nutrients are recommended for soybean during flowering, or should I get a soil test first?
- No raw response was captured.

### SOYBEAN-05 — What signs mean soybean is ready to harvest, and how should seed be stored after threshing?
- Evidence status: `supported`; grounding accepted: `False`.
- Rejected claim: `Soybean pods turn grey‑black, indicating physiological maturity; harvest immediately after this colour change to avoid shattering losses. 【Source 1: soybeanicariisrextensionbulletin182023.pdf, Page 57】`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Harvest mature cobs promptly to prevent spoilage. 【Source 3: soybeanmanagementadvisory.pdf, Page 22】`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `If the harvested material is intended for seed, thresh it at a thresher speed of 350 – 400 rpm. 【Source 2: soybeanicariisrextensionbulletin182023.pdf, Page 59】`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Rejected claim: `Reliable supporting information was not found in the curated ICAR knowledge base for this query regarding seed storage after threshing.`; reasons: `claim_changes_or_omits_evidence_polarity, claim_numeric_values_or_units_do_not_match_evidence, claim_omits_a_stage_or_condition_qualifier`.
- Redacted raw response:
```text
- Soybean pods turn grey‑black, indicating physiological maturity; harvest immediately after this colour change to avoid shattering losses. 【Source 1: soybean_icar_iisr_extension_bulletin_18_2023.pdf, Page 57】

- Harvest mature cobs promptly to prevent spoilage. 【Source 3: soybean_management_advisory.pdf, Page 22】

- If the harvested material is intended for seed, thresh it at a thresher speed of 350 – 400 rpm. 【Source 2: soybean_icar_iisr_extension_bulletin_18_2023.pdf, Page 59】

- Reliable supporting information was not found in the curated ICAR knowledge base for this query regarding seed storage after threshing.
```

### SOYBEAN-06 — Should I spray soybean for rust tomorrow in Indore if humidity is high?
- No raw response was captured.

### SOYBEAN-07 — What fertilizer dose should I use if I do not know my soybean soil type or growth stage?
- No response body; request failed: `Groq quota or rate limit exceeded`, HTTP `429`, rate headers `{"retry-after": "1", "x-ratelimit-limit-requests": "100", "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-requests": "23", "x-ratelimit-remaining-tokens": "1591", "x-ratelimit-reset-requests": "18h28m48s", "x-ratelimit-reset-tokens": "48.067s"}`. No retry was performed.

## Rate limits and timeouts

- HTTP 429 responses in current full run: 5.
- Groq documents `retry-after` and `x-ratelimit-*` response headers. Available allow-listed headers are persisted per failed query in `per_query_diagnostics.jsonl`; no account dashboard was accessed.
- The service performs one request per query and does not retry 429 or timeouts. The configured timeout is recorded above. A timeout does not prove the server did not process the request, so retrying automatically could increase quota pressure.

## Grounding behavior and limitations

- The original verifier required every provider claim to be an exact normalized substring of one evidence sentence. That rejected conservative rewordings and formatting headings as well as genuinely unsupported claims.
- The revised verifier allows only conservative lexical paraphrases whose substantive terms, numeric values, negation, and listed stage/condition qualifiers match a single validated evidence passage. It splits independent action clauses, checks explicit source/page citations against retrieved validated references, and rejects unsupported terms or mismatched citations.
- This is not a semantic entailment model. Unrecognized synonyms or claim segmentation ambiguities may still be rejected; that is an intentional safe fallback rather than a relaxed evidence rule.
- Raw provider content is redacted for configured keys, bearer/API tokens, emails, phone numbers, and IPv4 addresses before persistence.

No crop-specific advice is accepted unless grounded against evidence that already passed the existing evidence and chemical-safety validation.
