import React, { useState } from 'react'
import { ActivityIcon, CheckCircleIcon, CopyIcon, MapPinIcon, SproutIcon } from './Icons'

function displayCrop(crop) {
  return crop ? crop.charAt(0).toUpperCase() + crop.slice(1) : null
}

export default function ResponseContextCard({ data }) {
  const [copied, setCopied] = useState(false)
  const [copyError, setCopyError] = useState('')

  if (!data) return null

  const hasCropInformation = data.crop || data.crop_stage || data.location
  const detectedIntents = Array.isArray(data.intents) && data.intents.length
    ? data.intents
    : data.intent
      ? [data.intent]
      : []
  const hasResponseMetadata = detectedIntents.length || data.interaction_id || data.timestamp || data.query

  if (!hasCropInformation && !hasResponseMetadata) return null

  const handleCopyId = async () => {
    try {
      if (!navigator.clipboard) {
        throw new Error('Clipboard access is unavailable in this browser.')
      }
      await navigator.clipboard.writeText(data.interaction_id)
      setCopied(true)
      setCopyError('')
      setTimeout(() => setCopied(false), 2000)
    } catch (error) {
      setCopyError(error.message || 'Unable to copy interaction ID.')
    }
  }

  return (
    <div className="card response-context-card">
      <div className="response-context-grid">
        {hasCropInformation && (
          <section className="response-context-section" aria-labelledby="crop-information-title">
            <div className="card-title-group">
              <SproutIcon size={17} className="card-icon text-emerald" />
              <h3 id="crop-information-title" className="card-title">Crop Information</h3>
            </div>
            <dl className="response-context-list">
              {data.crop && (
                <div className="response-context-item">
                  <dt>Crop</dt>
                  <dd>{displayCrop(data.crop)}</dd>
                </div>
              )}
              {data.crop_stage && (
                <div className="response-context-item">
                  <dt>Growth stage</dt>
                  <dd>{data.crop_stage}</dd>
                </div>
              )}
              {data.location && (
                <div className="response-context-item">
                  <dt><MapPinIcon size={13} /> Location</dt>
                  <dd>{data.location}</dd>
                </div>
              )}
            </dl>
          </section>
        )}

        {hasResponseMetadata && (
          <section className="response-context-section" aria-labelledby="response-metadata-title">
            <div className="card-title-group">
              <ActivityIcon size={17} className="card-icon text-emerald" />
              <h3 id="response-metadata-title" className="card-title">Response Details</h3>
            </div>
            <dl className="response-context-list">
              {detectedIntents.length > 0 && (
                <div className="response-context-item">
                  <dt>Intents</dt>
                  <dd>{detectedIntents.join(', ')}</dd>
                </div>
              )}
              {data.timestamp && (
                <div className="response-context-item">
                  <dt>Timestamp</dt>
                  <dd>{data.timestamp}</dd>
                </div>
              )}
              {data.interaction_id && (
                <div className="response-context-item">
                  <dt>Interaction ID</dt>
                  <dd className="response-interaction-id">
                    <code>{data.interaction_id}</code>
                    <button
                      type="button"
                      className="interaction-id-chip"
                      onClick={handleCopyId}
                      aria-label="Copy interaction ID"
                    >
                      {copied ? <CheckCircleIcon size={14} className="text-emerald" /> : <CopyIcon size={14} className="text-muted" />}
                      <span>{copied ? 'Copied' : 'Copy'}</span>
                    </button>
                  </dd>
                </div>
              )}
              {data.query && (
                <div className="response-context-item response-context-query">
                  <dt>Query</dt>
                  <dd>{data.query}</dd>
                </div>
              )}
            </dl>
            {copyError && <p className="response-copy-error" role="status">{copyError}</p>}
          </section>
        )}
      </div>
    </div>
  )
}
