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

export default function AdvisoryCard({ data }) {
  if (!data) return null

  const parsed = parseStructuredAdvisory(data.advisory)

  return (
    <div className="card advisory-card">
      <div className="card-header">
        <div className="card-title-group">
          <SproutIcon size={18} className="card-icon text-emerald" />
          <h3 className="card-title">Generated Agricultural Advisory</h3>
        </div>

        <div className="grounding-status-container">
          {data.evidence_grounded === true ? (
            <div className="badge badge-grounded">
              <ShieldCheckIcon size={14} className="badge-icon" />
              <span>Grounded in ICAR Evidence</span>
            </div>
          ) : data.evidence_grounded === false ? (
            <div className="badge badge-ungrounded">
              <AlertTriangleIcon size={14} className="badge-icon" />
              <span>Insufficient Domain Evidence</span>
            </div>
          ) : null}
        </div>
      </div>

      {/* Main Content Area */}
      <div className="advisory-content-area">
        {parsed?.type === 'ungrounded' && (
          <div className="ungrounded-alert-card">
            <div className="alert-header">
              <AlertTriangleIcon size={18} className="alert-icon text-amber" />
              <h4 className="alert-title">Strict Hallucination Prevention Triggered</h4>
            </div>
            <p className="alert-message">{parsed.message}</p>
            <div className="alert-footnote">
              <InfoIcon size={14} className="footnote-icon" />
              <span>
                Under AgriIntel RAG safety guidelines, the system refuses to fabricate unverified pesticide dosages or chemical formulations when authentic source documents lack coverage.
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

            {parsed.disclaimer && (
              <div className="advisory-disclaimer-box">
                <InfoIcon size={14} className="disclaimer-icon text-muted" />
                <span className="disclaimer-text">{parsed.disclaimer}</span>
              </div>
            )}
          </div>
        )}

        {parsed?.type === 'markdown' && (
          <div className="advisory-generic-wrapper">
            <MarkdownRenderer content={parsed.rawText} />
          </div>
        )}
      </div>
    </div>
  )
}
