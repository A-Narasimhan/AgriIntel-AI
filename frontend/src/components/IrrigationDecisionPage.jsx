import React, { useState } from 'react'
import { apiRequest } from '../utils/api'
import WeatherCard from './WeatherCard'
import IrrigationDecisionCard from './IrrigationDecisionCard'
import { DropletIcon, MapPinIcon, ActivityIcon, AlertTriangleIcon, SparklesIcon } from './Icons'

const CROPS = [
  { value: 'rice', label: 'Rice (Paddy)' },
  { value: 'cotton', label: 'Cotton' },
  { value: 'maize', label: 'Maize (Corn)' },
  { value: 'groundnut', label: 'Groundnut (Peanut)' },
  { value: 'soybean', label: 'Soybean' },
]

const STAGE_SUGGESTIONS = [
  'tillering',
  'vegetative',
  'flowering',
  'boll formation',
  'pegging',
  'grain filling',
  'maturity',
]

export default function IrrigationDecisionPage({ token, farmer, onUnauthorized }) {
  const [crop, setCrop] = useState(farmer?.preferred_crops?.[0] || 'cotton')
  const [cropStage, setCropStage] = useState('')
  const [location, setLocation] = useState(farmer?.location || '')
  const [fieldObservation, setFieldObservation] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [decision, setDecision] = useState(null)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    setDecision(null)

    try {
      const payload = { crop }
      if (cropStage.trim()) payload.crop_stage = cropStage.trim()
      if (location.trim()) payload.location = location.trim()
      if (fieldObservation.trim()) payload.field_observation = fieldObservation.trim()

      const data = await apiRequest('/decision-support/irrigation', {
        method: 'POST',
        body: payload,
        token,
        onUnauthorized,
      })
      setDecision(data)
    } catch (err) {
      setError(err.message || 'Unable to evaluate irrigation decision.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="app-main">
      <div className="sidebar-column">
        <div className="card query-form-card">
          <div className="card-header">
            <div className="card-title-group">
              <DropletIcon size={18} className="card-icon text-blue" />
              <h2 className="card-title">Irrigation Decision Support</h2>
            </div>
          </div>
          <p className="kb-description">
            Evaluates explicit rules combining crop type, growth stage, retrieved agronomic evidence, and Open-Meteo weather/forecast. Leave location or stage blank to verify safe missing-data handling.
          </p>

          <form onSubmit={handleSubmit} className="query-form">
            <div className="form-group">
              <label htmlFor="irr-crop" className="form-label">Crop Type</label>
              <div className="select-wrapper">
                <select
                  id="irr-crop"
                  className="form-control select-control"
                  value={crop}
                  onChange={e => setCrop(e.target.value)}
                >
                  {CROPS.map(c => (
                    <option key={c.value} value={c.value}>{c.label}</option>
                  ))}
                </select>
              </div>
            </div>

            <div className="form-group">
              <label htmlFor="irr-stage" className="form-label">Crop Growth Stage</label>
              <div className="input-with-icon">
                <ActivityIcon size={16} className="input-icon text-muted" />
                <input
                  id="irr-stage"
                  type="text"
                  className="form-control input-control"
                  placeholder="e.g. flowering, pegging, boll formation"
                  value={cropStage}
                  onChange={e => setCropStage(e.target.value)}
                />
              </div>
              <div className="stage-suggestions">
                {STAGE_SUGGESTIONS.map(st => (
                  <button
                    key={st}
                    type="button"
                    className={`stage-chip ${cropStage === st ? 'preset-chip-active' : ''}`}
                    onClick={() => setCropStage(st)}
                  >
                    {st}
                  </button>
                ))}
              </div>
            </div>

            <div className="form-group">
              <label htmlFor="irr-location" className="form-label">Location (District / Town)</label>
              <div className="input-with-icon">
                <MapPinIcon size={16} className="input-icon text-muted" />
                <input
                  id="irr-location"
                  type="text"
                  className="form-control input-control"
                  placeholder="e.g. Warangal, Guntur, Indore"
                  value={location}
                  onChange={e => setLocation(e.target.value)}
                />
              </div>
              <span className="field-hint">Used to fetch Open-Meteo current weather and 3-day rainfall forecast.</span>
            </div>

            <div className="form-group">
              <label htmlFor="irr-obs" className="form-label">Manual Field Observation (Optional)</label>
              <textarea
                id="irr-obs"
                className="form-control textarea-control"
                rows={3}
                placeholder="Optional note from inspecting the field (e.g. topsoil feels dry, mild midday wilting). No sensor value is assumed."
                value={fieldObservation}
                onChange={e => setFieldObservation(e.target.value)}
              />
            </div>

            <div className="form-actions">
              <button type="submit" className="btn btn-primary" disabled={loading}>
                {loading ? (
                  <>
                    <div className="spinner" />
                    <span>Evaluating Irrigation Rules...</span>
                  </>
                ) : (
                  <>
                    <SparklesIcon size={16} />
                    <span>Evaluate Irrigation Decision</span>
                  </>
                )}
              </button>
            </div>
          </form>
        </div>
      </div>

      <div className="content-column">
        {!decision && !error && !loading && (
          <div className="card empty-state-card">
            <div className="empty-state-inner">
              <div className="empty-state-icon-wrapper">
                <DropletIcon size={34} className="text-blue" />
              </div>
              <h3 className="empty-state-title">Evidence-Grounded Irrigation Evaluation</h3>
              <p className="empty-state-description">
                Returns one of three explicit outcomes: <strong>Irrigation recommended</strong>, <strong>Irrigation can potentially be deferred</strong>, or <strong>Additional information required</strong>. Soil moisture is never invented or claimed without a sensor.
              </p>
            </div>
          </div>
        )}

        {loading && (
          <div className="card loading-card" role="status">
            <div className="loading-content">
              <div className="loading-spinner-large" />
              <h3 className="loading-title">Evaluating Evidence & Weather Rules...</h3>
            </div>
          </div>
        )}

        {error && !loading && (
          <div className="card error-card" role="alert">
            <div className="error-card-header">
              <AlertTriangleIcon size={20} className="text-rose" />
              <h3 className="error-title">Decision Evaluation Error</h3>
            </div>
            <p className="error-detail">{error}</p>
          </div>
        )}

        {decision && !loading && (
          <div className="results-wrapper">
            <IrrigationDecisionCard decision={decision} />
            <WeatherCard weather={decision.weather} />
          </div>
        )}
      </div>
    </main>
  )
}
