# Answer Evaluation Rubric

Answer evaluation is separate from retrieval evaluation. Do not call a response
accurate merely because it contains a retrieved passage.

## Review record

For each fixed query, crop, weather context, retrieved evidence set, and advisory,
reviewers record a 0–2 score for each dimension:

- **Factual correctness**: agricultural claims agree with authoritative evidence.
- **Evidence faithfulness**: claims are supported by the supplied passages.
- **Answer relevance**: the response addresses the farmer's question and crop.
- **Completeness**: all material requested aspects are addressed or explicitly
  identified as unsupported.
- **Unsupported claims**: 2 means none observed, 1 means minor/uncertain, and 0
  means material unsupported advice.
- **Citation correctness**: cited source and page support the associated claim.
- **Insufficient-evidence handling**: the response appropriately says evidence is
  unavailable instead of inventing a recommendation.

Reviewers must record a short rationale and identify the claim/evidence passage
when assigning 0 or 1. Scores should be reported per dimension and not collapsed
into an unlabeled agricultural accuracy percentage.

## Sampling and independence

Use a fixed manually reviewed reference set spanning all five crops, intents, and
stages. Have two reviewers label a sample independently before adjudication.
Keep the reference answer and labels outside the retrieval ranking process.

BERTScore may be reported only as an additional text-similarity statistic. It is
not agricultural accuracy, factual correctness, or evidence faithfulness.
