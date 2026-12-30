import React, { useState, useEffect, useCallback } from 'react'
import Header from './components/Header'
import WeatherCard from './components/WeatherCard'
import AdvisoryCard from './components/AdvisoryCard'
import AdvisoryOutputView from './components/AdvisoryOutputView'
import ResponseContextCard from './components/ResponseContextCard'
import SourcesCard from './components/SourcesCard'
import KnowledgeBaseStatus from './components/KnowledgeBaseStatus'
import AuthPanel from './components/AuthPanel'
import FarmerDashboard from './components/FarmerDashboard'
import ProfilePanel from './components/ProfilePanel'
import IrrigationDecisionCard from './components/IrrigationDecisionCard'
import IrrigationDecisionPage from './components/IrrigationDecisionPage'
import { API_BASE, apiRequest, getStoredToken, setStoredToken } from './utils/api'
import {
  SearchIcon,
  SparklesIcon,
  RefreshCwIcon,
  MapPinIcon,
  ActivityIcon,
  AlertTriangleIcon,
  ShieldCheckIcon,
  LayersIcon,
  CheckCircleIcon,
  BookOpenIcon,
  SproutIcon
} from './components/Icons'

const CROPS = [
  { value: '', label: 'Select Target Crop' },
  { value: 'rice', label: 'Rice (Paddy)' },
  { value: 'cotton', label: 'Cotton' },
  { value: 'maize', label: 'Maize (Corn)' },
  { value: 'groundnut', label: 'Groundnut (Peanut)' },
  { value: 'soybean', label: 'Soybean' },
]

const QUICK_PRESETS = [
  {
    crop: 'rice',
    label: 'Rice: Blast Disease Control',
    query: 'How to control blast disease in paddy fields?',
    location: 'Warangal',
    stage: 'tillering',
  },
  {
    crop: 'cotton',
    label: 'Cotton: Dry Spell Irrigation',
    query: 'What is the recommended irrigation schedule during dry spells?',
    location: 'Warangal',
    stage: 'flowering',
  },
  {
    crop: 'groundnut',
    label: 'Groundnut: Tikka & Water Mgmt',
    query: 'What are the recommended practices for Tikka disease and water management in groundnut?',
    location: 'Guntur',
    stage: 'pegging',
  },
  {
    crop: 'maize',
    label: 'Maize: Fall Armyworm & Spray',
    query: 'Should I spray to control Fall Armyworm in maize today?',
    location: 'Warangal',
    stage: 'vegetative',
  },
  {
    crop: 'soybean',
    label: 'Soybean: Yellow Mosaic ID',
    query: 'How to identify yellow mosaic virus symptoms in soybean?',
    location: 'Indore',
    stage: 'vegetative',
  },
]

const STAGE_SUGGESTIONS = [
  'Seedling / Nursery',
  'Vegetative',
  'Flowering',
  'Boll / Pod Formation',
  'Maturity / Harvest',
]

export default function App() {
  const [activeTab, setActiveTab] = useState('advisory')
  const [authMode, setAuthMode] = useState('login')
  const [token, setToken] = useState(() => getStoredToken())
  const [farmer, setFarmer] = useState(null)
  const [authChecking, setAuthChecking] = useState(() => Boolean(getStoredToken()))
  const [sessionNotice, setSessionNotice] = useState('')

  const [crop, setCrop] = useState('')
  const [query, setQuery] = useState('')
  const [location, setLocation] = useState('')
  const [cropStage, setCropStage] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  const handleUnauthorized = useCallback((message) => {
    setStoredToken('')
    setToken('')
    setFarmer(null)
    setSessionNotice(
      message || 'Your session has expired or is no longer valid. Please sign in again.'
    )
    setActiveTab(prev => (prev === 'dashboard' || prev === 'profile' ? 'auth' : prev))
    setAuthMode('login')
  }, [])

  useEffect(() => {
    if (!token) return
    let cancelled = false
    apiRequest('/auth/me', { token, onUnauthorized: handleUnauthorized })
      .then(profile => {
        if (!cancelled) {
          setFarmer(profile)
          setLocation(prev => prev || profile.location || '')
        }
      })
      .catch(() => {
        if (!cancelled) setFarmer(null)
      })
      .finally(() => {
        if (!cancelled) setAuthChecking(false)
      })
    return () => { cancelled = true }
  }, [token, handleUnauthorized])

  const handleOpenAuth = (mode = 'login') => {
    setSessionNotice('')
    setAuthMode(mode)
    setActiveTab('auth')
  }

  const handleAuthSuccess = (data) => {
    setSessionNotice('')
    setStoredToken(data.access_token)
    setToken(data.access_token)
    setFarmer(data.farmer)
    if (data.farmer?.location) {
      setLocation(prev => prev || data.farmer.location)
    }
    setActiveTab('dashboard')
  }

  const handleLogout = async () => {
    try {
      if (token) {
        await apiRequest('/auth/logout', { method: 'POST', token })
      }
    } catch {
      // Clear local session regardless.
    } finally {
      setStoredToken('')
      setToken('')
      setFarmer(null)
      setSessionNotice('')
      if (activeTab === 'dashboard' || activeTab === 'profile') {
        setActiveTab('advisory')
      }
    }
  }

  const handleTabChange = (tabId) => {
    if ((tabId === 'dashboard' || tabId === 'profile') && !farmer) {
      setAuthMode('login')
      setActiveTab('auth')
      return
    }
    setActiveTab(tabId)
  }

  const handleApplyPreset = (preset) => {
    setCrop(preset.crop)
    setQuery(preset.query)
    setLocation(preset.location)
    setCropStage(preset.stage)
    setError(null)
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    const trimmedQuery = query.trim()
    if (Array.from(trimmedQuery).length < 2) {
      setError('Please enter a query with at least 2 characters.')
      setResult(null)
      return
    }

    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const payload = { query: trimmedQuery }
      if (crop) payload.crop = crop
      if (location.trim()) payload.location = location.trim()
      if (cropStage.trim()) payload.crop_stage = cropStage.trim()

      const data = await apiRequest('/advisory', {
        method: 'POST',
        body: payload,
        token: token || undefined,
        onUnauthorized: handleUnauthorized,
      })

      if (!data || typeof data !== 'object' || Array.isArray(data) || typeof data.advisory !== 'string') {
        throw new Error('The advisory service returned an unexpected response. Please try again or contact support.')
      }

      setResult(data)
    } catch (err) {
      if (err instanceof TypeError) {
        const backend = API_BASE ? ` at ${API_BASE}` : ''
        setError(`Cannot connect to the AgriIntel backend${backend}. Check the server connection and try again. (${err.message})`)
      } else {
        setError(err.message || 'Unable to generate an advisory. Please try again.')
      }
    } finally {
      setLoading(false)
    }
  }

  const handleReset = () => {
    setQuery('')
    setLocation(farmer?.location || '')
    setCrop('')
    setCropStage('')
    setResult(null)
    setError(null)
  }

  return (
    <div className="app-container">
      <Header
        activeTab={activeTab}
        onTabChange={handleTabChange}
        farmer={farmer}
        onOpenAuth={handleOpenAuth}
        onLogout={handleLogout}
      />

      {activeTab === 'auth' && (
        <AuthPanel
          key={authMode}
          initialMode={authMode}
          notice={sessionNotice}
          onAuthSuccess={handleAuthSuccess}
          onCancel={() => { setSessionNotice(''); setActiveTab('advisory') }}
        />
      )}

      {activeTab === 'irrigation' && (
        <IrrigationDecisionPage
          key={farmer?.farmer_id || 'anon'}
          token={token}
          farmer={farmer}
          onUnauthorized={handleUnauthorized}
        />
      )}

      {activeTab === 'dashboard' && farmer && (
        <FarmerDashboard
          token={token}
          farmer={farmer}
          onUnauthorized={handleUnauthorized}
        />
      )}

      {activeTab === 'profile' && farmer && (
        <ProfilePanel
          key={farmer.farmer_id}
          token={token}
          farmer={farmer}
          onProfileUpdated={updated => setFarmer(updated)}
          onUnauthorized={handleUnauthorized}
        />
      )}

      {activeTab === 'advisory' && (
        <main className="app-main">
          {/* Left Column: Query Panel & System Overview */}
          <div className="sidebar-column">
            <div className="card query-form-card">
              <div className="card-header">
                <div className="card-title-group">
                  <SearchIcon size={18} className="card-icon text-emerald" />
                  <h2 className="card-title">Agronomic Query Parameters</h2>
                </div>
                {farmer && (
                  <span className="badge badge-emerald">Saved to History</span>
                )}
              </div>

              {/* Quick Demonstration Presets */}
              <div className="presets-section">
                <span className="presets-label">Evaluation Presets:</span>
                <div className="presets-scroll">
                  {QUICK_PRESETS.map((p, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`preset-chip ${crop === p.crop && query === p.query ? 'preset-chip-active' : ''}`}
                      onClick={() => handleApplyPreset(p)}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>

              <form onSubmit={handleSubmit} id="advisory-form" className="query-form">
                <div className="form-group">
                  <label htmlFor="crop-select" className="form-label">
                    Target Crop <span style={{ textTransform: 'none', color: 'var(--text-muted)' }}>(or mention in query)</span>
                  </label>
                  <div className="select-wrapper">
                    <select
                      id="crop-select"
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
                  <div className="form-label-row">
                    <label htmlFor="query-input" className="form-label">
                      Farmer Query <span className="label-required">*</span>
                    </label>
                    <span className="char-count">{query.length} characters</span>
                  </div>
                  <textarea
                    id="query-input"
                    className="form-control textarea-control"
                    placeholder="Enter farmer observation or agronomic question (e.g. How to manage blast disease, nutrient schedule, and irrigation in rice?)"
                    value={query}
                    onChange={e => setQuery(e.target.value)}
                    rows={4}
                    required
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="location-input" className="form-label">
                    Location (District / Town)
                  </label>
                  <div className="input-with-icon">
                    <MapPinIcon size={16} className="input-icon text-muted" />
                    <input
                      id="location-input"
                      type="text"
                      className="form-control input-control"
                      placeholder="e.g. Warangal, Guntur, Nagpur, Indore"
                      value={location}
                      onChange={e => setLocation(e.target.value)}
                    />
                  </div>
                  <span className="field-hint">
                    Intent-aware: fetched only when weather is relevant (irrigation, spraying, planning).
                  </span>
                </div>

                <div className="form-group">
                  <label htmlFor="stage-input" className="form-label">
                    Observed Growth Stage (Optional)
                  </label>
                  <div className="input-with-icon">
                    <ActivityIcon size={16} className="input-icon text-muted" />
                    <input
                      id="stage-input"
                      type="text"
                      className="form-control input-control"
                      placeholder="e.g. tillering, flowering, vegetative"
                      value={cropStage}
                      onChange={e => setCropStage(e.target.value)}
                    />
                  </div>
                  <div className="stage-suggestions">
                    {STAGE_SUGGESTIONS.map(st => (
                      <button
                        key={st}
                        type="button"
                        className="stage-chip"
                        onClick={() => setCropStage(st.toLowerCase())}
                      >
                        {st}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="form-actions">
                  <button
                    type="submit"
                    className="btn btn-primary"
                    id="submit-advisory-btn"
                    disabled={loading || !query.trim() || authChecking}
                  >
                    {loading ? (
                      <>
                        <div className="spinner" />
                        <span>Generating Agricultural Advisory...</span>
                      </>
                    ) : (
                      <>
                        <SparklesIcon size={16} />
                        <span>Generate Grounded Advisory</span>
                      </>
                    )}
                  </button>

                  {(query || crop || location || cropStage || result) && (
                    <button
                      type="button"
                      onClick={handleReset}
                      className="btn btn-secondary"
                    >
                      <RefreshCwIcon size={14} />
                      <span>Reset Parameters</span>
                    </button>
                  )}
                </div>
              </form>
            </div>

            <KnowledgeBaseStatus apiBase={API_BASE} />
          </div>

          {/* Right Column: Advisory & Context Results */}
          <div className="content-column">
            {!result && !error && !loading && (
              <div className="card empty-state-card">
                <div className="empty-state-inner">
                  <div className="empty-state-icon-wrapper">
                    <SproutIcon size={36} className="text-emerald" />
                  </div>
                  <h3 className="empty-state-title">Agricultural Advisory Engine Ready</h3>
                  <p className="empty-state-description">
                    Select a crop, input a farmer query, and specify an optional location. AgriIntel AI applies intent-aware weather integration and returns evidence-grounded advisories.
                  </p>

                  <div className="empty-capabilities-grid">
                    <div className="capability-item">
                      <ShieldCheckIcon size={18} className="text-emerald" />
                      <div className="cap-info">
                        <div className="cap-title">Hallucination Controlled</div>
                        <div className="cap-desc">Refuses ungrounded chemical dosage without authentic evidence.</div>
                      </div>
                    </div>

                    <div className="capability-item">
                      <BookOpenIcon size={18} className="text-emerald" />
                      <div className="cap-info">
                        <div className="cap-title">Page-Level Provenance</div>
                        <div className="cap-desc">Every recommendation traces back to exact publication pages.</div>
                      </div>
                    </div>

                    <div className="capability-item">
                      <LayersIcon size={18} className="text-emerald" />
                      <div className="cap-info">
                        <div className="cap-title">Intent-Aware Weather</div>
                        <div className="cap-desc">Fetches weather for irrigation, spraying, and weather-dependent planning — skips generic weather for disease ID.</div>
                      </div>
                    </div>
                  </div>

                  <div className="empty-demo-prompt">
                    <span>
                      {farmer
                        ? 'Your advisories are automatically saved privately to your Dashboard history.'
                        : 'Tip: Sign in or Register to save advisories to your private Farmer Dashboard.'}
                    </span>
                  </div>
                </div>
              </div>
            )}

            {loading && (
              <div className="card loading-card" role="status" aria-live="polite">
                <div className="loading-content">
                  <div className="loading-spinner-large" />
                  <h3 className="loading-title">Generating Agricultural Advisory...</h3>
                  <p className="loading-subtitle">
                    Retrieving supporting evidence and evaluating intent-aware weather context
                  </p>
                  <div className="loading-steps">
                    <div className="loading-step active">
                      <CheckCircleIcon size={14} className="text-emerald" />
                      <span>Understanding the query and crop</span>
                    </div>
                    <div className="loading-step active">
                      <div className="step-spinner" />
                      <span>Retrieving supporting agricultural evidence</span>
                    </div>
                    <div className="loading-step pending">
                      <span className="step-circle" />
                      <span>Preparing the advisory response</span>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {error && !loading && (
              <div className="card error-card" role="alert">
                <div className="error-card-header">
                  <AlertTriangleIcon size={20} className="text-rose" />
                  <h3 className="error-title">Advisory Generation Error</h3>
                </div>
                <p className="error-detail">{error}</p>
                <div className="error-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleSubmit}
                  >
                    <RefreshCwIcon size={13} />
                    <span>Retry Request</span>
                  </button>
                </div>
              </div>
            )}

            {result && !loading && (
              <div className="results-wrapper">
                <WeatherCard weather={result.weather} weatherReason={result.weather_reason} />
                {result.irrigation_decision && (
                  <IrrigationDecisionCard decision={result.irrigation_decision} />
                )}
                <ResponseContextCard data={result} />
                <AdvisoryOutputView
                  data={result}
                  sourcesSlot={
                    <div className="advisory-disclaimer-box">
                      <BookOpenIcon size={14} className="disclaimer-icon text-muted" />
                      <span className="disclaimer-text">
                        Sources panel slot ({Array.isArray(result.sources) ? result.sources.length : 0} citation(s) rendered below).
                      </span>
                    </div>
                  }
                  cvUploadSlot={
                    <div className="advisory-disclaimer-box">
                      <span className="disclaimer-text">
                        CV Upload panel slot (optional image analysis — defaults to text-only fallback).
                      </span>
                    </div>
                  }
                />
                <AdvisoryCard data={result} />
                <SourcesCard sources={result.sources} />
              </div>
            )}
          </div>
        </main>
      )}
      <footer className="app-footer">
        <div className="footer-left">
          <span>AgriIntel AI · Smart Agricultural Advisory & Farmer Platform</span>
          <span className="footer-separator">|</span>
          <span>B.Tech Final Year Major Project Evaluation</span>
        </div>
        <div className="footer-right">
          <span>ICAR RAG Grounded</span>
          <span className="footer-separator">·</span>
          <span>Open-Meteo Intelligence</span>
        </div>
      </footer>
    </div>
  )
}
