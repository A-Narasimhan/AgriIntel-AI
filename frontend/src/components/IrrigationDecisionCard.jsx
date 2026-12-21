import React from 'react'
import {
  DropletIcon,
  ShieldCheckIcon,
  AlertTriangleIcon,
  InfoIcon,
  CheckCircleIcon,
  BookOpenIcon,
} from './Icons'

const OUTCOME_META = {
  irrigation_recommended: {
    badgeClass: 'badge-emerald',
    cardClass: 'decision-card-recommend',
    icon: CheckCircleIcon,
  },
  irrigation_can_be_deferred: {
    badgeClass: 'badge-blue',
    cardClass: 'decision-card-defer',
    icon: DropletIcon,
  },
  additional_information_required: {
    badgeClass: 'badge-amber',
    cardClass: 'decision-card-info',
    icon: AlertTriangleIcon,
  },
}

export default function IrrigationDecisionCard({ decision }) {
  if (!decision) return null

  const meta = OUTCOME_META[decision.outcome] || OUTCOME_META.additional_information_required
  const OutcomeIcon = meta.icon

  return (
    <div className={`card decision-card ${meta.cardClass}`}>
      <div className="card-header">
        <div className="card-title-group">
          <DropletIcon size={18} className="card-icon text-blue" />
          <h3 className="card-title">Weather-Aware Irrigation Decision Support</h3>
        </div>
        <span className={`badge ${meta.badgeClass}`}>
          <OutcomeIcon size={14} />
          <span>{decision.outcome_label}</span>
        </span>
      </div>

      <p className="decision-explanation">{decision.explanation}</p>

      <div className="inline-alert inline-alert-info">
        <InfoIcon size={15} className="text-blue" />
        <span>{decision.soil_moisture_notice}</span>
      </div>

      {decision.field_observation_used && (
        <div className="decision-obs-note">
          <strong>Farmer field observation:</strong> {decision.field_observation_used}
        </div>
      )}

      {decision.missing_inputs?.length > 0 && (
        <div className="decision-section">
          <h4 className="decision-section-title">Missing Inputs</h4>
          <div className="missing-chips">
            {decision.missing_inputs.map(item => (
              <span key={item} className="badge badge-amber">
                {item.replaceAll('_', ' ')}
              </span>
            ))}
          </div>
        </div>
      )}

      {decision.reasons?.length > 0 && (
        <div className="decision-section">
          <h4 className="decision-section-title">Decision Reasoning</h4>
          <ul className="decision-list">
            {decision.reasons.map((reason, idx) => (
              <li key={idx}>{reason}</li>
            ))}
          </ul>
        </div>
      )}

      {decision.rules_evaluated?.length > 0 && (
        <div className="decision-section">
          <h4 className="decision-section-title">Rules Evaluated</h4>
          <div className="rules-grid">
            {decision.rules_evaluated.map(rule => (
              <div key={rule.rule_id} className={`rule-row rule-${rule.status}`}>
                <div className="rule-row-header">
                  <span className="rule-label">{rule.label}</span>
                  <span className={`rule-status-pill rule-pill-${rule.status}`}>
                    {rule.status.replace('_', ' ')}
                  </span>
                </div>
                <p className="rule-detail">{rule.detail}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {decision.next_steps?.length > 0 && (
        <div className="decision-section">
          <h4 className="decision-section-title">Recommended Next Steps</h4>
          <ul className="decision-list">
            {decision.next_steps.map((step, idx) => (
              <li key={idx}>{step}</li>
            ))}
          </ul>
        </div>
      )}

      {decision.sources?.length > 0 && (
        <div className="decision-section">
          <h4 className="decision-section-title">
            <BookOpenIcon size={14} className="text-emerald" /> Cited Agronomic Evidence ({decision.sources.length})
          </h4>
          <div className="decision-citations">
            {decision.sources.map((src, idx) => (
              <div key={idx} className="decision-citation-item">
                <div className="decision-citation-head">
                  <strong>{src.title}</strong>
                  {src.page != null && <span className="source-tag source-tag-page">Page {src.page}</span>}
                </div>
                {src.excerpt && <p className="decision-citation-excerpt">&ldquo;{src.excerpt}&rdquo;</p>}
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="decision-footer">
        <ShieldCheckIcon size={13} className="text-emerald" />
        <span>
          {decision.evidence_grounded
            ? 'Grounded in retrieved crop-specific agronomic evidence and Open-Meteo weather data.'
            : 'Insufficient evidence to issue a recommend/defer decision — additional information requested safely.'}
        </span>
      </div>
    </div>
  )
}
