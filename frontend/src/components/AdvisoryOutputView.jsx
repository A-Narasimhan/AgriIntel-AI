import React from 'react'
import {
  ShieldCheckIcon,
  AlertTriangleIcon,
  InfoIcon,
  BookOpenIcon,
  SproutIcon,
} from './Icons'
import { parseStructuredAdvisory, formatInlineText } from '../utils/advisoryParser'
import MarkdownRenderer from './MarkdownRenderer'

const STATUS_BADGE_MAP = {
  supported: { className: 'badge badge-grounded', label: 'Evidence: supported' },
  partial: { className: 'badge badge-partial', label: 'Evidence: partial' },
  insufficient: { className: 'badge badge-ungrounded', label: 'Evidence: insufficient' },
}

const STATE_BANNER_MAP = {
  evidence_supported: null,
  limited_evidence_precaution: {
    title: 'Limited evidence — general precautions only',
    note: 'Some aspects of this query are supported by curated publications; gaps are withheld rather than guessed.',
  },
  no_safe_recommendation: {
    title: 'Safe abstention — recommendation withheld',
    note: 'Reliable crop-specific evidence was not found. Consult a local KVK or ICAR extension officer before taking action.',
  },
}

/**
 * Advisory Output View (Backend & Integration Lead UI slice).
 * Renders structured advisory output, evidence_grounded/evidence_status badges,
 * safe-refusal banners, and clean placeholder slots for teammate Sources and CV Upload panels.
 */
export default function AdvisoryOutputView({ data, sourcesSlot = null, cvUploadSlot = null }) {
  if (!data) return null

  const parsed = parseStructuredAdvisory(data.advisory)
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
  const statusBadge = STATUS_BADGE_MAP[evidenceStatus] || STATUS_BADGE_MAP.insufficient
  const refusalBanner = STATE_BANNER_MAP[advisoryState]
  const recommendations = Array.isArray(data.recommendations) ? data.recommendations : []

  return (
    <section className="card advisory-card" aria-label="Advisory Output View">
      <div className="card-header">
        <div className="card-title-group">
          <SproutIcon size={18} className="card-icon text-emerald" />
          <h3 className="card-title">Advisory Output</h3>
        </div>

        <div className="grounding-status-container">
          <span className={statusBadge.className}>
            {evidenceStatus === 'supported' ? (
              <ShieldCheckIcon size={14} className="badge-icon" />
            ) : (
              <AlertTriangleIcon size={14} className="badge-icon" />
            )}
            <span>{statusBadge.label}</span>
          </span>
          <span className={data.evidence_grounded ? 'badge badge-grounded' : 'badge badge-ungrounded'}>
            <span>{data.evidence_grounded ? 'Grounded' : 'Ungrounded / Partial'}</span>
          </span>
        </div>
      </div>

      {refusalBanner && (
        <div className="ungrounded-alert-card" role="status">
          <div className="alert-header">
            <AlertTriangleIcon size={18} className="alert-icon text-amber" />
            <h4 className="alert-title">{refusalBanner.title}</h4>
          </div>
          <p className="recommendation-detail">{refusalBanner.note}</p>
        </div>
      )}

      <div className="advisory-content-area">
        {recommendations.length > 0 && (
          <div className="recommendations-list">
            <div className="section-subheading">
              <span>Validated Actions</span>
              <span className="rec-count-badge">{recommendations.length}</span>
            </div>
            {recommendations.map((rec, idx) => (
              <article className="recommendation-item-card" key={`${rec.priority || 'planned'}-${idx}`}>
                <div className="rec-badge-col">
                  <span className="rec-number-badge">{String(idx + 1).padStart(2, '0')}</span>
                </div>
                <div className="rec-body-col">
                  <div className="rec-text-body">{formatInlineText(rec.action)}</div>
                  {rec.timing_or_conditions && (
                    <p className="recommendation-detail">
                      Timing: {formatInlineText(rec.timing_or_conditions)}
                    </p>
                  )}
                </div>
              </article>
            ))}
          </div>
        )}

        {parsed?.type === 'markdown' || parsed?.type === 'ungrounded' ? (
          <div className="advisory-generic-wrapper">
            <MarkdownRenderer content={parsed.rawText || parsed.message || data.advisory} />
          </div>
        ) : (
          parsed?.rawText && recommendations.length === 0 && (
            <div className="advisory-generic-wrapper">
              <MarkdownRenderer content={parsed.rawText} />
            </div>
          )
        )}

        {data.advisory && !parsed?.rawText && parsed?.type === 'structured' && (
          <div className="advisory-disclaimer-box">
            <InfoIcon size={14} className="disclaimer-icon text-muted" />
            <span className="disclaimer-text">{parsed.disclaimer || 'Review cited sources before field application.'}</span>
          </div>
        )}
      </div>

      {/* Teammate slot: Sources panel */}
      <div className="advisory-slot advisory-sources-slot" data-slot="sources">
        {sourcesSlot || (
          <div className="advisory-disclaimer-box">
            <BookOpenIcon size={14} className="disclaimer-icon text-muted" />
            <span className="disclaimer-text">
              Sources panel slot ({Array.isArray(data.sources) ? data.sources.length : 0} citation(s) attached).
            </span>
          </div>
        )}
      </div>

      {/* Teammate slot: CV Upload panel */}
      <div className="advisory-slot advisory-cv-slot" data-slot="cv-upload">
        {cvUploadSlot || (
          <div className="advisory-disclaimer-box">
            <InfoIcon size={14} className="disclaimer-icon text-muted" />
            <span className="disclaimer-text">
              CV Upload panel slot (optional image input — defaults to text-only fallback).
            </span>
          </div>
        )}
      </div>
    </section>
  )
}
