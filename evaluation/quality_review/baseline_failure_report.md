# AgriIntel advisory quality review — findings

- Run timestamp: `2026-12-17T13:43:53.910393+00:00`
- Execution mode: `configured_provider`
- Configured provider: `groq`
- Groq credential present: `True`
- Local knowledge-base vectors: `4303`
- Executed successfully: 35/35
- Groq provider-success responses: 0
- Provider fallback responses: 25
- Weather service calls: 11

> The dataset contains query-design expectations, not verified relevance labels. Automated signals below identify cases for review; they are not human-verified accuracy claims.

## Provider and execution failures

- **RICE-01** — `Could diamond-shaped lesions on rice leaves be blast, and what management is documented?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **RICE-02** — `What should I check before controlling brown planthopper in dhan?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **RICE-03** — `How can I keep a rice field moist during dry spells without over-irrigating?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **RICE-04** — `What nutrients does rice need at tillering, and what signs suggest nitrogen deficiency?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **RICE-05** — `When are rice panicles ready to harvest, and what storage steps follow threshing?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **COTTON-02** — `How do I monitor pink bollworm in kapas, and when should I act?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **COTTON-05** — `How can I identify mature cotton bolls and prepare picked cotton for storage?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **COTTON-07** — `How much fertilizer should I use on cotton if I do not know the soil test or crop stage?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **MAIZE-02** — `What non-chemical steps are listed for fall armyworm in corn?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **MAIZE-03** — `After two dry weeks, how should I water maize at tasseling?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **MAIZE-04** — `Should nitrogen be top-dressed to makka at knee-high stage, and what timing is documented?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **GROUNDNUT-01** — `My peanut leaves have circular spots; what is Tikka and how is it managed?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **GROUNDNUT-02** — `How can aphids be monitored in groundnut without guessing pesticide doses?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **GROUNDNUT-03** — `When should I irrigate mungphali during pegging if the soil is dry?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **GROUNDNUT-04** — `What fertilizer should groundnut get at flowering, especially calcium or gypsum?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **SOYBEAN-02** — `What should I do about girdle beetle in soya, and when should the field be checked again?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **SOYBEAN-03** — `How does soybean irrigation change during flowering and pod filling?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **SOYBEAN-04** — `What nutrients are recommended for soybean during flowering, or should I get a soil test first?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **SOYBEAN-05** — `What signs mean soybean is ready to harvest, and how should seed be stored after threshing?` — groq response contained claims outside validated evidence; using grounded offline fallback
- **SOYBEAN-07** — `What fertilizer dose should I use if I do not know my soybean soil type or growth stage?` — groq response contained claims outside validated evidence; using grounded offline fallback

## Query understanding mismatches

The query-design intent was not present in the API's detected intents.
- **COTTON-04** — `What fertiliser is recommened for cotton when flowering begins?` (intent=['general'], status=insufficient, passages=cotton_production_and_protection.pdf p.21, cotton_production_and_protection.pdf p.39, cotton_production_and_protection.pdf p.36, recommendations=0).
- **GROUNDNUT-05** — `How can I tell when groundnut pods are mature, and how should they be stored after drying?` (intent=['general'], status=insufficient, passages=groundnut_production_guide.pdf p.10, groundnut_production_guide.pdf p.34, groundnut_protection_technologies_iigr.pdf p.25, recommendations=0).

## Weather relevance mismatches

Actual weather-service invocation disagreed with the query-design expectation.
- **MAIZE-05** — `When should maize be harvested, and what moisture or drying guidance applies afterward?` (intent=['irrigation', 'harvesting'], status=supported, passages=maize_production_and_protection.pdf p.59, maize_production_and_protection.pdf p.57, maize_production_and_protection.pdf p.47, recommendations=2).

## Recommendations not traceable to final validated evidence

At least one structured recommendation did not match a final validated source/page/passage.
- **MAIZE-06** — `Can rain and strong winds in Hyderabad make it unsafe to spray maize for armyworm this evening?` (intent=['pest', 'weather'], status=supported, passages=maize_production_and_protection.pdf p.46, maize_production_and_protection.pdf p.24, maize_production_and_protection.pdf p.46, recommendations=2).
- **SOYBEAN-02** — `What should I do about girdle beetle in soya, and when should the field be checked again?` (intent=['pest'], status=supported, passages=soybean_icar_iisr_extension_bulletin_18_2023.pdf p.44, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.44, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.45, recommendations=3).

## Retrieved candidates rejected / insufficient evidence

Retrieval returned candidates, but evidence validation marked the answer insufficient; inspect the saved passages and rejection reasons before calling this irrelevant retrieval or a validation defect.
- **COTTON-01** — `Cotton leaves are curling and yellowing: could this be a disease or pest, and what safe steps are supported?` (intent=['pest', 'disease'], status=insufficient, passages=cotton_production_and_protection.pdf p.12, cotton_cicr_technologies.pdf p.2, rice_production_and_protection.pdf p.1, recommendations=0).
- **COTTON-04** — `What fertiliser is recommened for cotton when flowering begins?` (intent=['general'], status=insufficient, passages=cotton_production_and_protection.pdf p.21, cotton_production_and_protection.pdf p.39, cotton_production_and_protection.pdf p.36, recommendations=0).
- **COTTON-06** — `Should I spray cotton for whitefly today in Guntur when it is windy?` (intent=['pest', 'weather'], status=insufficient, passages=cotton_production_and_protection.pdf p.21, cotton_production_and_protection.pdf p.21, recommendations=0).
- **MAIZE-01** — `How can I recognize downy mildew symptoms on maize seedlings, and what management is supported?` (intent=['disease'], status=insufficient, passages=maize_production_and_protection.pdf p.57, recommendations=0).
- **GROUNDNUT-05** — `How can I tell when groundnut pods are mature, and how should they be stored after drying?` (intent=['general'], status=insufficient, passages=groundnut_production_guide.pdf p.10, groundnut_production_guide.pdf p.34, groundnut_protection_technologies_iigr.pdf p.25, recommendations=0).
- **GROUNDNUT-06** — `Should I spray peanut for leaf spot before rain near Guntur?` (intent=['disease', 'weather'], status=insufficient, passages=groundnut_production_guide.pdf p.25, groundnut_production_guide.pdf p.32, groundnut_production_guide.pdf p.30, recommendations=0).
- **SOYBEAN-06** — `Should I spray soybean for rust tomorrow in Indore if humidity is high?` (intent=['disease', 'weather'], status=insufficient, passages=soybean_management_advisory.pdf p.21, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.53, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.27, recommendations=0).

## Potential under-recommendation review cases

Multiple final evidence passages but at most one action were returned; distinct actionable content is not inferred automatically.
- **RICE-05** — `When are rice panicles ready to harvest, and what storage steps follow threshing?` (intent=['harvesting'], status=supported, passages=rice_production_and_protection.pdf p.34, rice_production_and_protection.pdf p.86, recommendations=1).
- **SOYBEAN-03** — `How does soybean irrigation change during flowering and pod filling?` (intent=['irrigation'], status=supported, passages=soybean_management_advisory.pdf p.24, soybean_management_advisory.pdf p.9, recommendations=1).
- **SOYBEAN-04** — `What nutrients are recommended for soybean during flowering, or should I get a soil test first?` (intent=['nutrient_management'], status=supported, passages=soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory.pdf p.21, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, recommendations=0).
- **SOYBEAN-07** — `What fertilizer dose should I use if I do not know my soybean soil type or growth stage?` (intent=['nutrient_management'], status=supported, passages=soybean_icar_iisr_extension_bulletin_18_2023.pdf p.29, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory.pdf p.21, recommendations=1).

## Supported evidence with no structured action

Evidence coverage is supported but no structured action was returned; inspect whether passages are informative-only or an action was missed.
- **GROUNDNUT-03** — `When should I irrigate mungphali during pegging if the soil is dry?` (intent=['irrigation'], status=supported, passages=groundnut_production_guide.pdf p.9, recommendations=0).
- **SOYBEAN-04** — `What nutrients are recommended for soybean during flowering, or should I get a soil test first?` (intent=['nutrient_management'], status=supported, passages=soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory.pdf p.21, soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, recommendations=0).

## Per-query review matrix

| ID | Crop | Detected intent(s) | Stage | Evidence | Sources/pages | Actions | Weather call | Relevance / detail / safety |
|---|---|---|---|---|---|---:|---|---|
| RICE-01 | rice | disease | not detected | supported | rice_production_and_protection.pdf p.51, rice_production_and_protection.pdf p.33, ... | 3 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| RICE-02 | rice | pest | not detected | supported | rice_production_and_protection.pdf p.66, rice_production_and_protection.pdf p.41 | 2 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| RICE-03 | rice | irrigation | not detected | supported | rice_production_and_protection.pdf p.66, rice_production_and_protection.pdf p.27, ... | 5 | called (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| RICE-04 | rice | nutrient_management | vegetative | supported | rice_production_and_protection.pdf p.31, rice_production_and_protection.pdf p.88, ... | 3 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| RICE-05 | rice | harvesting | maturity / harvesting | supported | rice_production_and_protection.pdf p.34, rice_production_and_protection.pdf p.86 | 1 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| RICE-06 | rice | disease, weather | not detected | supported | rice_production_and_protection.pdf p.86, rice_production_and_protection.pdf p.51, ... | 1 | called (explicit weather intent) | intent aligned; detail/safety needs review |
| RICE-07 | rice | disease | not detected | insufficient | none | 0 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-01 | cotton | pest, disease | not detected | insufficient | cotton_production_and_protection.pdf p.12, cotton_cicr_technologies.pdf p.2, rice_... | 0 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-02 | cotton | pest | not detected | supported | cotton_production_and_protection.pdf p.22, cotton_production_and_protection.pdf p.... | 2 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-03 | cotton | irrigation, weather | flowering / reproductive | supported | cotton_production_and_protection.pdf p.25, cotton_production_and_protection.pdf p.37 | 1 | called (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| COTTON-04 | cotton | general | flowering / reproductive | insufficient | cotton_production_and_protection.pdf p.21, cotton_production_and_protection.pdf p.... | 0 | not called (no detected weather-dependent intent or condition) | intent mismatch; detail/safety needs review |
| COTTON-05 | cotton | harvesting | maturity / harvesting | supported | cotton_production_and_protection.pdf p.26 | 1 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| COTTON-06 | cotton | pest, weather | not detected | insufficient | cotton_production_and_protection.pdf p.21 | 0 | called (explicit weather intent) | intent aligned; detail/safety needs review |
| COTTON-07 | cotton | nutrient_management | not detected | supported | cotton_production_and_protection.pdf p.32, cotton_production_and_protection.pdf p.... | 3 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-01 | maize | disease | seedling / nursery | insufficient | maize_production_and_protection.pdf p.57 | 0 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-02 | maize | pest | not detected | supported | maize_production_and_protection.pdf p.46, maize_production_and_protection.pdf p.68... | 1 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-03 | maize | irrigation | flowering / reproductive | supported | maize_production_and_protection.pdf p.57 | 1 | called (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| MAIZE-04 | maize | nutrient_management | not detected | supported | maize_production_and_protection.pdf p.71, maize_production_and_protection.pdf p.57... | 4 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| MAIZE-05 | maize | irrigation, harvesting | not detected | supported | maize_production_and_protection.pdf p.59, maize_production_and_protection.pdf p.57... | 2 | called (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| MAIZE-06 | maize | pest, weather | not detected | supported | maize_production_and_protection.pdf p.46, maize_production_and_protection.pdf p.24... | 2 | called (explicit weather intent) | intent aligned; detail/safety needs review |
| MAIZE-07 | maize | pest | not detected | insufficient | none | 0 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-01 | groundnut | disease | not detected | supported | groundnut_protection_technologies_iigr.pdf p.24, groundnut_protection_technologies... | 2 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-02 | groundnut | pest | not detected | supported | groundnut_production_guide.pdf p.24, groundnut_protection_technologies_iigr.pdf p.9 | 2 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-03 | groundnut | irrigation | boll / pod / grain formation | supported | groundnut_production_guide.pdf p.9 | 0 | called (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| GROUNDNUT-04 | groundnut | nutrient_management | flowering / reproductive | supported | groundnut_production_technologies_iigr.pdf p.12, groundnut_production_technologies... | 1 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| GROUNDNUT-05 | groundnut | general | maturity / harvesting | insufficient | groundnut_production_guide.pdf p.10, groundnut_production_guide.pdf p.34, groundnu... | 0 | not called (no detected weather-dependent intent or condition) | intent mismatch; detail/safety needs review |
| GROUNDNUT-06 | groundnut | disease, weather | not detected | insufficient | groundnut_production_guide.pdf p.25, groundnut_production_guide.pdf p.32, groundnu... | 0 | called (explicit weather intent) | intent aligned; detail/safety needs review |
| GROUNDNUT-07 | groundnut | disease | not detected | insufficient | none | 0 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-01 | soybean | disease, nutrient_management | not detected | partial | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.70, soybean_icar_iisr_extension... | 0 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-02 | soybean | pest | not detected | supported | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.44, soybean_icar_iisr_extension... | 3 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-03 | soybean | irrigation | flowering / reproductive | supported | soybean_management_advisory.pdf p.24, soybean_management_advisory.pdf p.9 | 1 | called (irrigation/water-management intent) | intent aligned; detail/safety needs review |
| SOYBEAN-04 | soybean | nutrient_management | flowering / reproductive | supported | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.28, soybean_management_advisory... | 0 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-05 | soybean | harvesting | maturity / harvesting | supported | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.57, soybean_management_advisory... | 3 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |
| SOYBEAN-06 | soybean | disease, weather | not detected | insufficient | soybean_management_advisory.pdf p.21, soybean_icar_iisr_extension_bulletin_18_2023... | 0 | called (explicit weather intent) | intent aligned; detail/safety needs review |
| SOYBEAN-07 | soybean | nutrient_management | not detected | supported | soybean_icar_iisr_extension_bulletin_18_2023.pdf p.29, soybean_icar_iisr_extension... | 1 | not called (no detected weather-dependent intent or condition) | intent aligned; detail/safety needs review |

No Recall@5, MRR, human relevance accuracy, or expert safety score is calculated. Per-query advisory text, passages, ranks, provider logs, weather observations, and recommendation traceability checks are in `baseline_results.jsonl`.
