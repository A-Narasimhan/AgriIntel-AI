import React, { useState, useEffect, useCallback } from 'react'
import { apiRequest, formatTimestamp } from '../utils/api'
import {
  SearchIcon,
  RefreshCwIcon,
  ShieldCheckIcon,
  AlertTriangleIcon,
  DropletIcon,
  BookOpenIcon,
  CalendarIcon,
} from './Icons'

const CROPS = ['', 'rice', 'cotton', 'maize', 'groundnut', 'soybean']
const INTENTS = ['', 'irrigation', 'disease', 'pest', 'nutrient_management', 'harvesting', 'weed', 'cultivation', 'weather']
const PAGE_SIZE = 10

export default function FarmerDashboard({ token, farmer, onUnauthorized }) {
  const [dashboard, setDashboard] = useState(null)
  const [history, setHistory] = useState({ total: 0, interactions: [] })
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const [search, setSearch] = useState('')
  const [cropFilter, setCropFilter] = useState('')
  const [intentFilter, setIntentFilter] = useState('')
  const [groundedFilter, setGroundedFilter] = useState('')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [offset, setOffset] = useState(0)
  const [expandedId, setExpandedId] = useState(null)
  const [deletingId, setDeletingId] = useState(null)

  const loadData = useCallback(async (overrideOffset) => {
    setLoading(true)
    setError('')
    const activeOffset = overrideOffset !== undefined ? overrideOffset : offset

    try {
      const params = new URLSearchParams()
      params.set('limit', String(PAGE_SIZE))
      params.set('offset', String(activeOffset))
      if (search.trim()) params.set('search', search.trim())
      if (cropFilter) params.set('crop', cropFilter)
      if (intentFilter) params.set('intent', intentFilter)
      if (groundedFilter !== '') params.set('evidence_grounded', groundedFilter)
      if (dateFrom) params.set('date_from', dateFrom)
      if (dateTo) params.set('date_to', dateTo)

      const [dashData, histData] = await Promise.all([
        apiRequest('/farmer/dashboard', { token, onUnauthorized }),
        apiRequest(`/farmer/interactions?${params.toString()}`, { token, onUnauthorized }),
      ])
      setDashboard(dashData)
      setHistory(histData)
    } catch (err) {
      setError(err.message || 'Unable to load dashboard data.')
    } finally {
      setLoading(false)
    }
  }, [token, offset, search, cropFilter, intentFilter, groundedFilter, dateFrom, dateTo, onUnauthorized])

  useEffect(() => {
    loadData()
  }, [loadData])

  const handleApplyFilters = (e) => {
    e.preventDefault()
    setOffset(0)
    loadData(0)
  }

  const handleClearFilters = () => {
    setSearch('')
    setCropFilter('')
    setIntentFilter('')
    setGroundedFilter('')
    setDateFrom('')
    setDateTo('')
    setOffset(0)
  }

  const handleDelete = async (interactionId) => {
    if (!window.confirm('Delete this interaction from your private history?')) return
    setDeletingId(interactionId)
    try {
      await apiRequest(`/farmer/interactions/${interactionId}`, {
        method: 'DELETE',
        token,
        onUnauthorized,
      })
      await loadData()
    } catch (err) {
      setError(err.message || 'Failed to delete interaction.')
    } finally {
      setDeletingId(null)
    }
  }

  const stats = dashboard?.stats

  return (
    <main className="dashboard-main">
      <div className="dashboard-header-row">
        <div>
          <h2 className="dashboard-title">Welcome back, {farmer?.full_name}</h2>
          <p className="dashboard-subtitle">
            Private advisory history & irrigation decisions
            {farmer?.location ? ` · Default location: ${farmer.location}` : ''}
          </p>
        </div>
        <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadData()} disabled={loading}>
          <RefreshCwIcon size={14} />
          <span>Refresh</span>
        </button>
      </div>

      {error && (
        <div className="inline-alert inline-alert-error" role="alert">
          <AlertTriangleIcon size={16} className="text-rose" />
          <span>{error}</span>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            style={{ marginLeft: 'auto' }}
            onClick={() => loadData()}
            disabled={loading}
          >
            Retry
          </button>
        </div>
      )}

      {/* KPI Summary Cards */}
      <div className="kpi-grid">
        <div className="card kpi-card">
          <span className="kpi-label">Total Interactions</span>
          <span className="kpi-value">{stats?.total_interactions ?? '—'}</span>
        </div>
        <div className="card kpi-card">
          <span className="kpi-label">Evidence-Grounded</span>
          <span className="kpi-value text-emerald">{stats?.grounded_interactions ?? '—'}</span>
        </div>
        <div className="card kpi-card">
          <span className="kpi-label">Irrigation Decisions</span>
          <span className="kpi-value text-blue">{stats?.irrigation_decisions_count ?? '—'}</span>
        </div>
        <div className="card kpi-card">
          <span className="kpi-label">Last Interaction</span>
          <span className="kpi-value kpi-value-sm">{formatTimestamp(stats?.last_interaction_at)}</span>
        </div>
      </div>

      {/* Crop & Intent Breakdown */}
      {(stats && (Object.keys(stats.crops_queried || {}).length > 0 || Object.keys(stats.intents_queried || {}).length > 0)) && (
        <div className="breakdown-grid">
          <div className="card breakdown-card">
            <h3 className="decision-section-title">Crops Queried</h3>
            <div className="pill-wrap">
              {Object.entries(stats.crops_queried).map(([c, count]) => (
                <span key={c} className="badge badge-emerald">
                  {c.charAt(0).toUpperCase() + c.slice(1)} · {count}
                </span>
              ))}
            </div>
          </div>
          <div className="card breakdown-card">
            <h3 className="decision-section-title">Query Intents</h3>
            <div className="pill-wrap">
              {Object.entries(stats.intents_queried).map(([i, count]) => (
                <span key={i} className="badge badge-neutral">
                  {i.replaceAll('_', ' ')} · {count}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Search & Filter Panel */}
      <form className="card filter-card" onSubmit={handleApplyFilters}>
        <div className="filter-grid">
          <div className="form-group mb-0">
            <label htmlFor="hist-search" className="form-label">Search History</label>
            <div className="input-with-icon">
              <SearchIcon size={15} className="input-icon text-muted" />
              <input
                id="hist-search"
                type="text"
                className="form-control input-control"
                placeholder="Query, advisory text, or location..."
                value={search}
                onChange={e => setSearch(e.target.value)}
              />
            </div>
          </div>

          <div className="form-group mb-0">
            <label htmlFor="hist-crop" className="form-label">Crop</label>
            <select
              id="hist-crop"
              className="form-control select-control"
              value={cropFilter}
              onChange={e => { setCropFilter(e.target.value); setOffset(0) }}
            >
              <option value="">All crops</option>
              {CROPS.filter(Boolean).map(c => (
                <option key={c} value={c}>{c.charAt(0).toUpperCase() + c.slice(1)}</option>
              ))}
            </select>
          </div>

          <div className="form-group mb-0">
            <label htmlFor="hist-intent" className="form-label">Intent</label>
            <select
              id="hist-intent"
              className="form-control select-control"
              value={intentFilter}
              onChange={e => { setIntentFilter(e.target.value); setOffset(0) }}
            >
              <option value="">All intents</option>
              {INTENTS.filter(Boolean).map(i => (
                <option key={i} value={i}>{i.replaceAll('_', ' ')}</option>
              ))}
            </select>
          </div>

          <div className="form-group mb-0">
            <label htmlFor="hist-grounded" className="form-label">Evidence Status</label>
            <select
              id="hist-grounded"
              className="form-control select-control"
              value={groundedFilter}
              onChange={e => { setGroundedFilter(e.target.value); setOffset(0) }}
            >
              <option value="">All</option>
              <option value="true">Grounded only</option>
              <option value="false">Limited / ungrounded</option>
            </select>
          </div>

          <div className="form-group mb-0">
            <label htmlFor="hist-from" className="form-label">From Date</label>
            <input
              id="hist-from"
              type="date"
              className="form-control"
              value={dateFrom}
              onChange={e => { setDateFrom(e.target.value); setOffset(0) }}
            />
          </div>

          <div className="form-group mb-0">
            <label htmlFor="hist-to" className="form-label">To Date</label>
            <input
              id="hist-to"
              type="date"
              className="form-control"
              value={dateTo}
              onChange={e => { setDateTo(e.target.value); setOffset(0) }}
            />
          </div>
        </div>
        <div className="filter-actions">
          <button type="submit" className="btn btn-primary btn-sm">Apply Filters</button>
          <button type="button" className="btn btn-secondary btn-sm" onClick={handleClearFilters}>Clear</button>
          <span className="filter-result-count">{history.total} matching record{history.total === 1 ? '' : 's'}</span>
        </div>
      </form>

      {/* History List */}
      <div className="card history-card">
        <div className="card-header">
          <div className="card-title-group">
            <BookOpenIcon size={18} className="card-icon text-emerald" />
            <h3 className="card-title">Query & Advisory History</h3>
          </div>
        </div>

        {loading ? (
          <p className="text-muted">Loading your private history...</p>
        ) : history.interactions.length === 0 ? (
          <div className="empty-history">
            <p className="text-muted">No interactions match the current filters. Run an advisory or irrigation decision check while signed in to populate your history.</p>
          </div>
        ) : (
          <div className="history-list">
            {history.interactions.map(item => {
              const isExpanded = expandedId === item.interaction_id
              return (
                <article key={item.interaction_id} className="history-item">
                  <div className="history-item-top">
                    <div className="history-badges">
                      <span className="source-tag source-tag-crop">
                        {item.crop.charAt(0).toUpperCase() + item.crop.slice(1)}
                      </span>
                      {item.intent && (
                        <span className="badge badge-neutral">
                          {item.intent.replaceAll('_', ' ')}
                        </span>
                      )}
                      {item.evidence_grounded ? (
                        <span className="badge badge-grounded">
                          <ShieldCheckIcon size={12} /> Grounded
                        </span>
                      ) : (
                        <span className="badge badge-partial">
                          <AlertTriangleIcon size={12} /> Limited Evidence
                        </span>
                      )}
                      {item.irrigation_decision?.outcome_label && (
                        <span className="badge badge-blue">
                          <DropletIcon size={12} /> {item.irrigation_decision.outcome_label}
                        </span>
                      )}
                      {item.weather_policy === 'skipped_not_relevant' && (
                        <span className="badge badge-neutral">Weather skipped</span>
                      )}
                    </div>
                    <div className="history-timestamp">
                      <CalendarIcon size={13} />
                      <span>{formatTimestamp(item.timestamp)}</span>
                    </div>
                  </div>

                  <p className="history-query">{item.query}</p>

                  <div className="history-meta-row">
                    <span>{item.location ? `Location: ${item.location}` : 'No location'}</span>
                    {item.crop_stage && <span>Stage: {item.crop_stage}</span>}
                    {item.weather_summary && <span>Weather: {item.weather_summary}</span>}
                    <span>{item.source_count} citation{item.source_count === 1 ? '' : 's'}</span>
                  </div>

                  {isExpanded && (
                    <div className="history-expanded">
                      <div className="history-advisory-box">
                        <h4 className="decision-section-title">Stored Advisory</h4>
                        <pre className="history-advisory-text">{item.advisory}</pre>
                      </div>
                      {item.citations?.length > 0 && (
                        <div className="history-citations">
                          <h4 className="decision-section-title">Citations</h4>
                          <ul>
                            {item.citations.map((src, idx) => (
                              <li key={idx}>
                                <strong>{src.title}</strong>
                                {src.page != null ? ` (Page ${src.page})` : ''}
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}

                  <div className="history-item-actions">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => setExpandedId(isExpanded ? null : item.interaction_id)}
                    >
                      {isExpanded ? 'Hide Details' : 'View Advisory'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      disabled={deletingId === item.interaction_id}
                      onClick={() => handleDelete(item.interaction_id)}
                    >
                      {deletingId === item.interaction_id ? 'Deleting...' : 'Delete'}
                    </button>
                  </div>
                </article>
              )
            })}
          </div>
        )}

        {history.total > PAGE_SIZE && (
          <div className="pagination-row">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
            >
              Previous
            </button>
            <span className="text-muted">
              Showing {offset + 1}–{Math.min(offset + PAGE_SIZE, history.total)} of {history.total}
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={offset + PAGE_SIZE >= history.total}
              onClick={() => setOffset(offset + PAGE_SIZE)}
            >
              Next
            </button>
          </div>
        )}
      </div>
    </main>
  )
}
