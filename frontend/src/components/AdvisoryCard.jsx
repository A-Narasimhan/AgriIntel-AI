import React from 'react'
import {
  ShieldCheckIcon,
  AlertTriangleIcon,
  BookOpenIcon,
  InfoIcon,
  SproutIcon
} from './Icons'
import { parseStructuredAdvisory, formatInlineText } from '../utils/advisoryParser'
import MarkdownRenderer from './MarkdownRenderer'
import RetrievalTrace from './RetrievalTrace'

function ActionableRecommendationList({ recommendations }) {
  const priorityLabels = {
    immediate: 'Immediate action',
    preventive: 'Preventive measure',
    monitoring: 'Monitoring',
    planned: 'Planned action',
  }

  return (
    <div className="recommendations-list">
      <div className="section-subheading">
        <span>Evidence-validated actions</span>
        <span className="rec-count-badge">{recommendations.length} Steps</span>
      </div>
      {recommendations.map((recommendation, index) => {
        const evidence = recommendation.supporting_evidence
        const citation = [
          evidence?.title,
          evidence?.source_id,
          evidence?.page != null ? `Page ${evidence.page}` : null,
        ].filter(Boolean).join(' · ')

        return (
          <article className="recommendation-item-card" key={`${evidence?.source_id || 'recommendation'}-${evidence?.page || ''}-${index}`}>
            <div className="rec-badge-col">
              <span className="rec-number-badge">{String(index + 1).padStart(2, '0')}</span>
            </div>
            <div className="rec-body-col">
              <span className={`recommendation-priority recommendation-priority-${recommendation.priority || 'planned'}`}>
                {priorityLabels[recommendation.priority] || priorityLabels.planned}
              </span>
              <div className="rec-text-body">{formatInlineText(recommendation.action)}</div>
              {recommendation.explanation && (
                <p className="recommendation-detail">
                  Explanation from the source: {formatInlineText(recommendation.explanation)}
                </p>
              )}
              {recommendation.timing_or_conditions && (
                <p className="recommendation-detail">
                  Timing / conditions: {formatInlineText(recommendation.timing_or_conditions)}
                </p>
              )}
              {evidence && (
                <details className="recommendation-evidence">
                  <summary>
                    <BookOpenIcon size={12} className="text-emerald" />
                    {citation || 'Supporting source'}
                  </summary>
                  {evidence.excerpt && <blockquote>{evidence.excerpt}</blockquote>}
                  {evidence.regional_scope && (
                    <small>Regional scope: {evidence.regional_scope}</small>
                  )}
                </details>
              )}
            </div>
          </article>
        )
      })}
    </div>
  )
}

export default function AdvisoryCard({ data }) {
  if (!data) return null

  const parsed = parseStructuredAdvisory(data.advisory)
  const structuredRecommendations = Array.isArray(data.recommendations)
    ? data.recommendations
    : []
  const evidenceStatus = data.evidence_status || (
    data.evidence_grounded === true
      ? 'supported'
      : data.sources?.length
        ? 'partial'
        : 'insufficient'
  )
  const advisoryState = data.advisory_state || (
    evidenceStatus === 'supported'
      ? 'evidence_supported'
      : evidenceStatus === 'partial'
        ? 'limited_evidence_precaution'
        : 'no_safe_recommendation'
  )
  const stateLabels = {
    evidence_supported: 'Evidence-supported advisory',
    limited_evidence_precaution: 'Limited evidence · general precautions',
    no_safe_recommendation: 'No safe recommendation · next steps',
  }
  const intentLabel = (intent) => intent.replaceAll('_', ' ')

  return (
    <div className="card advisory-card">
      <div className="card-header">
        <div className="card-title-group">
          <SproutIcon size={18} className="card-icon text-emerald" />
          <h3 className="card-title">Generated Agricultural Advisory</h3>
        </div>

        <div className="grounding-status-container">
          {advisoryState === 'evidence_supported' ? (
            <div className="badge badge-grounded">
              <ShieldCheckIcon size={14} className="badge-icon" />
              <span>{stateLabels[advisoryState]}</span>
            </div>
          ) : advisoryState === 'limited_evidence_precaution' ? (
            <div className="badge badge-partial">
              <AlertTriangleIcon size={14} className="badge-icon" />
              <span>{stateLabels[advisoryState]}</span>
            </div>
          ) : advisoryState === 'no_safe_recommendation' ? (
            <div className="badge badge-ungrounded">
              <AlertTriangleIcon size={14} className="badge-icon" />
              <span>{stateLabels[advisoryState]}</span>
            </div>
          ) : null}
        </div>
      </div>

      {(data.supported_intents?.length > 0 || data.unsupported_intents?.length > 0) && (
        <div className="intent-coverage">
          {data.supported_intents?.length > 0 && (
            <span>
              Supported: {data.supported_intents.map(intentLabel).join(', ')}
            </span>
          )}
          {data.unsupported_intents?.length > 0 && (
            <span>
              Evidence gap: {data.unsupported_intents.map(intentLabel).join(', ')}
            </span>
          )}
        </div>
      )}

      <RetrievalTrace trace={data.retrieval_trace} />

      {/* Main Content Area */}
      <div className="advisory-content-area">
        {structuredRecommendations.length > 0 && (
          <ActionableRecommendationList recommendations={structuredRecommendations} />
        )}

        {parsed?.type === 'ungrounded' && (
          <div className="ungrounded-alert-card">
            <div className="alert-header">
              <AlertTriangleIcon size={18} className="alert-icon text-amber" />
              <h4 className="alert-title">Evidence gap — recommendation withheld</h4>
            </div>
            <MarkdownRenderer content={parsed.message} />
            <div className="alert-footnote">
              <InfoIcon size={14} className="footnote-icon" />
              <span>
                No crop-specific diagnosis or treatment is provided without validated evidence. Use the safe next steps below and consult a local KVK or ICAR extension officer.
              </span>
            </div>
          </div>
        )}

        {parsed?.type === 'structured' && (
          <div className="structured-recommendations-wrapper">
            {parsed.weatherAlert && (
              <div className="weather-alert-banner">
                <AlertTriangleIcon size={16} className="text-amber" />
                <span className="weather-alert-text">
                  {formatInlineText(parsed.weatherAlert)}
                </span>
              </div>
            )}

            {structuredRecommendations.length === 0 && (
              <div className="recommendations-list">
                <div className="section-subheading">
                  <span>Domain Recommendations from Curated Publications</span>
                  <span className="rec-count-badge">{parsed.recommendations.length} Steps</span>
                </div>

                {parsed.recommendations.map((rec, idx) => (
                  <div key={idx} className="recommendation-item-card">
                    <div className="rec-badge-col">
                      <span className="rec-number-badge">
                        {String(rec.number || idx + 1).padStart(2, '0')}
                      </span>
                    </div>
                    <div className="rec-body-col">
                      <div className="rec-text-body">
                        {formatInlineText(rec.text)}
                      </div>

                      {rec.citation && (
                        <div className="rec-citation-tag">
                          <BookOpenIcon size={12} className="citation-icon text-emerald" />
                          <span className="citation-text">{rec.citation}</span>
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {parsed.disclaimer && (
              <div className="advisory-disclaimer-box">
                <InfoIcon size={14} className="disclaimer-icon text-muted" />
                <span className="disclaimer-text">{parsed.disclaimer}</span>
              </div>
            )}
            {parsed.fallbackNotice && (
              <div className="ungrounded-alert-card">
                <div className="alert-header">
                  <AlertTriangleIcon size={18} className="alert-icon text-amber" />
                  <h4 className="alert-title">Limited evidence and safe next steps</h4>
                </div>
                <MarkdownRenderer content={parsed.fallbackNotice} />
              </div>
            )}
          </div>
        )}

        {parsed?.type === 'markdown' && structuredRecommendations.length === 0 && (
          <div className="advisory-generic-wrapper">
            <MarkdownRenderer content={parsed.rawText} />
          </div>
        )}
      </div>
    </div>
  )
}
