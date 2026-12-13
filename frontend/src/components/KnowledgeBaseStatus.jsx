import React, { useEffect, useState } from 'react'
import { DatabaseIcon, LayersIcon, ShieldCheckIcon, CheckCircleIcon } from './Icons'

const CROPS_META = [
  { name: 'Rice', crop: 'rice', institute: 'ICAR National Advisory' },
  { name: 'Cotton', crop: 'cotton', institute: 'ICAR & CICR Technical' },
  { name: 'Maize', crop: 'maize', institute: 'ICAR National Advisory' },
  { name: 'Groundnut', crop: 'groundnut', institute: 'ICAR & DGR Bulletins' },
  { name: 'Soybean', crop: 'soybean', institute: 'ICAR National Advisory' },
]

export default function KnowledgeBaseStatus({ apiBase = '' }) {
  const [counts, setCounts] = useState(null)
  const [loadError, setLoadError] = useState('')
  const [loading, setLoading] = useState(true)
  const [retryAttempt, setRetryAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()

    async function loadCounts() {
      setLoading(true)
      setCounts(null)
      try {
        const response = await fetch(`${apiBase}/crops`, {
          signal: controller.signal,
        })
        if (!response.ok) {
          throw new Error(
            response.status === 502
              ? 'The API gateway returned HTTP 502. Check that the FastAPI backend is running, then retry.'
              : `The knowledge base API returned HTTP ${response.status}. Check the backend, then retry.`,
          )
        }
        const data = await response.json()
        const knowledgeBaseCounts = data?.knowledge_base_counts
        if (
          !knowledgeBaseCounts
          || !Number.isInteger(knowledgeBaseCounts.total_vectors)
          || !knowledgeBaseCounts.vectors_by_crop
          || !CROPS_META.every(crop =>
            Number.isInteger(knowledgeBaseCounts.vectors_by_crop[crop.crop])
          )
        ) {
          throw new Error('Knowledge base count data is unavailable.')
        }
        setCounts(knowledgeBaseCounts)
        setLoadError('')
      } catch (error) {
        if (error.name !== 'AbortError') {
          setLoadError(
            error instanceof TypeError
              ? 'Could not connect to the knowledge base API. Check the FastAPI backend, then retry.'
              : error.message || 'Unable to load knowledge base counts.',
          )
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }

    loadCounts()
    return () => controller.abort()
  }, [apiBase, retryAttempt])

  return (
    <div className="card kb-status-card">
      <div className="card-header">
        <div className="card-title-group">
          <DatabaseIcon size={16} className="card-icon text-emerald" />
          <h3 className="card-title">Curated Knowledge Base</h3>
        </div>
        <span className="badge badge-emerald">
          {counts ? `${counts.total_vectors.toLocaleString()} Chunks` : loadError ? 'Counts unavailable' : loading ? 'Loading counts…' : 'Counts unavailable'}
        </span>
      </div>

      <div className="kb-description">
        Authentic Indian Council of Agricultural Research (ICAR) publications indexed with strict page-level citation mapping.
      </div>

      <div className="kb-crops-list">
        {CROPS_META.map(crop => (
          <div key={crop.name} className="kb-crop-row">
            <div className="kb-crop-info">
              <CheckCircleIcon size={14} className="kb-check-icon text-emerald" />
              <span className="kb-crop-name">{crop.name}</span>
              <span className="kb-crop-institute">{crop.institute}</span>
            </div>
            <span className="kb-crop-chunks">
              {counts
                ? `${(counts.vectors_by_crop[crop.crop] ?? 0).toLocaleString()} chunks`
                : loadError
                  ? 'Unavailable'
                  : loading
                    ? 'Loading…'
                    : 'Unavailable'}
            </span>
          </div>
        ))}
      </div>
      {loadError && (
        <div className="kb-count-error" role="status">
          <span>{loadError}</span>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setRetryAttempt(attempt => attempt + 1)}
          >
            Retry
          </button>
        </div>
      )}

      <div className="kb-tech-footer">
        <div className="kb-tech-item">
          <LayersIcon size={12} className="text-muted" />
          <span>all-MiniLM-L6-v2 (384-dim)</span>
        </div>
        <div className="kb-tech-item">
          <ShieldCheckIcon size={12} className="text-muted" />
          <span>Page Boundary Preserved</span>
        </div>
      </div>
    </div>
  )
}
