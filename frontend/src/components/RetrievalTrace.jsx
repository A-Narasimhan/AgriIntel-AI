import React from 'react'

function CandidateList({ candidates, scoreLabel }) {
  if (!candidates?.length) {
    return <p className="trace-empty">No candidates were returned at this stage.</p>
  }

  return (
    <ol className="trace-candidate-list">
      {candidates.map((candidate, index) => (
        <li key={`${candidate.chunk_id || candidate.source || 'candidate'}-${index}`}>
          <div className="trace-candidate-heading">
            <strong>
              {candidate.rank != null ? `Rank ${candidate.rank}` : 'Rank unavailable'}
              {candidate.source ? ` · ${candidate.source}` : ''}
              {candidate.page != null ? ` · p. ${candidate.page}` : ''}
            </strong>
            {candidate.score != null && (
              <span>{scoreLabel}: {Number(candidate.score).toFixed(4)}</span>
            )}
          </div>
          {candidate.title && <div className="trace-muted">{candidate.title}</div>}
          {candidate.crop && <div className="trace-muted">Crop metadata: {candidate.crop}</div>}
        </li>
      ))}
    </ol>
  )
}

function EvidenceDecisions({ decisions }) {
  if (!decisions?.length) {
    return <p className="trace-empty">No candidate-level decisions were recorded.</p>
  }

  return (
    <ul className="trace-decision-list">
      {decisions.map((decision, index) => (
        <li key={`${decision.chunk_id || decision.stage}-${index}`}>
          <span className={`trace-outcome trace-outcome-${decision.outcome}`}>
            {decision.outcome}
          </span>
          <span className="trace-decision-stage">{decision.stage.replaceAll('_', ' ')}</span>
          {decision.intent && <span className="trace-muted">({decision.intent.replaceAll('_', ' ')})</span>}
          <p>{decision.reason}</p>
          {(decision.source || decision.page != null) && (
            <small className="trace-muted">
              {[decision.source, decision.page != null ? `page ${decision.page}` : null]
                .filter(Boolean)
                .join(' · ')}
            </small>
          )}
        </li>
      ))}
    </ul>
  )
}

export default function RetrievalTrace({ trace }) {
  if (!trace) return null

  const runs = trace.retrieval_runs || []
  const validation = trace.evidence_validation || {}
  const generation = trace.advisory_generation || {}
  const statusLabel = {
    supported: 'Supported',
    partial: 'Partial evidence',
    insufficient: 'Insufficient evidence',
  }[validation.status] || 'Not reported'

  return (
    <details className="retrieval-trace">
      <summary>How was this answer generated?</summary>
      <div className="retrieval-trace-content">
        <ol className="trace-stages">
          <li>
            <h4>Query understanding</h4>
            <p className="trace-query">{trace.query}</p>
            <div className="trace-facts">
              {trace.crop && <span>Crop: {trace.crop}</span>}
              {trace.intent && <span>Primary intent: {trace.intent.replaceAll('_', ' ')}</span>}
              {trace.crop_stage && <span>Growth stage: {trace.crop_stage}</span>}
              {trace.location && <span>Location: {trace.location}</span>}
              {trace.disease_terms?.length > 0 && (
                <span>Disease terms: {trace.disease_terms.join(', ')}</span>
              )}
              {trace.pest_terms?.length > 0 && (
                <span>Pest terms: {trace.pest_terms.join(', ')}</span>
              )}
              {trace.topics?.length > 0 && <span>Topics: {trace.topics.join(', ')}</span>}
            </div>
          </li>

          <li>
            <h4>Semantic retrieval</h4>
            {runs.map((run, index) => (
              <section className="trace-run" key={`semantic-${run.intent || index}`}>
                {runs.length > 1 && <h5>{run.intent?.replaceAll('_', ' ') || `Run ${index + 1}`}</h5>}
                <p className="trace-muted">
                  Cosine-similarity candidates returned by the vector search.
                  {run.metadata_filter?.semantic_filter_applied
                    ? ` Crop metadata filter: ${run.metadata_filter.crop}.`
                    : ' Crop metadata filter was not applied.'}
                </p>
                <CandidateList
                  candidates={run.semantic_candidates}
                  scoreLabel="Similarity"
                />
              </section>
            ))}
          </li>

          <li>
            <h4>Lexical retrieval</h4>
            {runs.map((run, index) => (
              <section className="trace-run" key={`lexical-${run.intent || index}`}>
                {runs.length > 1 && <h5>{run.intent?.replaceAll('_', ' ') || `Run ${index + 1}`}</h5>}
                <p className="trace-muted">
                  BM25 keyword candidates and their scores from this execution.
                </p>
                <CandidateList candidates={run.lexical_candidates} scoreLabel="BM25" />
              </section>
            ))}
          </li>

          <li>
            <h4>RRF fusion and ranking</h4>
            {runs.map((run, index) => (
              <section className="trace-run" key={`fusion-${run.intent || index}`}>
                {runs.length > 1 && <h5>{run.intent?.replaceAll('_', ' ') || `Run ${index + 1}`}</h5>}
                {run.rrf_k != null && (
                  <p className="trace-muted">
                    Reciprocal Rank Fusion, k={run.rrf_k}; ranks below are the observed fused order.
                  </p>
                )}
                {!run.rrf_k && (
                  <p className="trace-muted">RRF was not applied for this retrieval mode.</p>
                )}
                <ol className="trace-candidate-list">
                  {(run.fusion_candidates || []).map((candidate, candidateIndex) => (
                    <li key={`${candidate.chunk_id || candidate.source || 'fusion'}-${candidateIndex}`}>
                      <strong>
                        {candidate.rank != null ? `RRF rank ${candidate.rank}` : 'RRF rank unavailable'}
                        {candidate.source ? ` · ${candidate.source}` : ''}
                        {candidate.page != null ? ` · p. ${candidate.page}` : ''}
                      </strong>
                      <span>
                        {candidate.fusion_score != null
                          ? `RRF score: ${Number(candidate.fusion_score).toFixed(6)}`
                          : 'No RRF score (not fused)'}
                      </span>
                    </li>
                  ))}
                </ol>
                <EvidenceDecisions decisions={run.filter_decisions} />
              </section>
            ))}
          </li>

          <li>
            <h4>Evidence validation · {statusLabel}</h4>
            <p className="trace-muted">
              Supported intents: {validation.supported_intents?.join(', ') || 'none'}.
              {' '}Uncovered intents: {validation.unsupported_intents?.join(', ') || 'none'}.
            </p>
            <EvidenceDecisions decisions={validation.decisions} />
            <div className="trace-final-evidence">
              <h5>Validated evidence passages</h5>
              {validation.final_evidence?.length ? (
                validation.final_evidence.map((passage, index) => (
                  <blockquote key={`${passage.source || passage.title || 'evidence'}-${index}`}>
                    <p>{passage.text}</p>
                    <footer>
                      {[
                        passage.title,
                        passage.source,
                        passage.page != null ? `Page ${passage.page}` : null,
                        passage.crop,
                      ].filter(Boolean).join(' · ') || 'Source metadata unavailable'}
                    </footer>
                  </blockquote>
                ))
              ) : (
                <p className="trace-empty">No evidence passage passed validation.</p>
              )}
            </div>
          </li>

          <li>
            <h4>Advisory generation</h4>
            <p>
              Method: {generation.method || 'not reported'}
              {generation.configured_provider
                ? ` · configured provider: ${generation.configured_provider}`
                : ''}
            </p>
            {generation.fallback_reason && (
              <p className="trace-muted">Fallback: {generation.fallback_reason}</p>
            )}
          </li>
        </ol>
      </div>
    </details>
  )
}
