import React, { useState } from 'react'
import { apiRequest } from '../utils/api'
import { ShieldCheckIcon, AlertTriangleIcon, SproutIcon } from './Icons'

const SUPPORTED_CROPS = ['rice', 'cotton', 'maize', 'groundnut', 'soybean']

export default function AuthPanel({ initialMode = 'login', notice = '', onAuthSuccess, onCancel }) {
  const [mode, setMode] = useState(initialMode)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [fullName, setFullName] = useState('')
  const [phone, setPhone] = useState('')
  const [location, setLocation] = useState('')
  const [stateRegion, setStateRegion] = useState('')
  const [farmSize, setFarmSize] = useState('')
  const [preferredCrops, setPreferredCrops] = useState([])
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')

  const toggleCrop = (crop) => {
    setPreferredCrops(prev => (prev.includes(crop) ? prev.filter(c => c !== crop) : [...prev, crop]))
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setSubmitting(true)

    try {
      let data
      if (mode === 'login') {
        data = await apiRequest('/auth/login', {
          method: 'POST',
          body: { email: email.trim(), password },
        })
      } else {
        const payload = {
          email: email.trim(),
          password,
          full_name: fullName.trim(),
          preferred_crops: preferredCrops,
        }
        if (phone.trim()) payload.phone = phone.trim()
        if (location.trim()) payload.location = location.trim()
        if (stateRegion.trim()) payload.state = stateRegion.trim()
        if (farmSize !== '' && !Number.isNaN(Number(farmSize))) {
          payload.farm_size_acres = Number(farmSize)
        }
        data = await apiRequest('/auth/register', {
          method: 'POST',
          body: payload,
        })
      }
      onAuthSuccess(data)
    } catch (err) {
      setError(err.message || 'Authentication failed. Please check your details and try again.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="auth-view-wrapper">
      <div className="card auth-card">
        <div className="auth-header">
          <div className="empty-state-icon-wrapper">
            <SproutIcon size={28} className="text-emerald" />
          </div>
          <h2 className="auth-title">
            {mode === 'login' ? 'Sign in to AgriIntel Farmer Portal' : 'Create Farmer Account'}
          </h2>
          <p className="auth-subtitle">
            {mode === 'login'
              ? 'Access your private query history, advisory records, and saved farm profile.'
              : 'Register to save your farm profile and track private weather-aware advisories.'}
          </p>
        </div>

        <div className="auth-tabs" role="tablist" aria-label="Authentication mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'login'}
            className={`auth-tab ${mode === 'login' ? 'auth-tab-active' : ''}`}
            onClick={() => { setMode('login'); setError('') }}
          >
            Sign In
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'register'}
            className={`auth-tab ${mode === 'register' ? 'auth-tab-active' : ''}`}
            onClick={() => { setMode('register'); setError('') }}
          >
            Register
          </button>
        </div>

        {notice && !error && (
          <div className="inline-alert inline-alert-warn" role="status">
            <AlertTriangleIcon size={16} className="text-amber" />
            <span>{notice}</span>
          </div>
        )}

        {error && (
          <div className="inline-alert inline-alert-error" role="alert">
            <AlertTriangleIcon size={16} className="text-rose" />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="query-form">
          {mode === 'register' && (
            <div className="form-group">
              <label htmlFor="auth-fullname" className="form-label">
                Full Name <span className="label-required">*</span>
              </label>
              <input
                id="auth-fullname"
                type="text"
                className="form-control"
                value={fullName}
                onChange={e => setFullName(e.target.value)}
                placeholder="e.g. Ramesh Reddy"
                required
                minLength={2}
              />
            </div>
          )}

          <div className="form-group">
            <label htmlFor="auth-email" className="form-label">
              Email Address <span className="label-required">*</span>
            </label>
            <input
              id="auth-email"
              type="email"
              className="form-control"
              value={email}
              onChange={e => setEmail(e.target.value)}
              placeholder="farmer@example.com"
              required
              autoComplete="email"
            />
          </div>

          <div className="form-group">
            <label htmlFor="auth-password" className="form-label">
              Password <span className="label-required">*</span>
            </label>
            <input
              id="auth-password"
              type="password"
              className="form-control"
              value={password}
              onChange={e => setPassword(e.target.value)}
              placeholder={mode === 'register' ? 'Min 8 characters with letters & numbers' : 'Enter your password'}
              required
              minLength={mode === 'register' ? 8 : 1}
              autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
            />
          </div>

          {mode === 'register' && (
            <>
              <div className="form-grid-2">
                <div className="form-group">
                  <label htmlFor="auth-location" className="form-label">Default Location</label>
                  <input
                    id="auth-location"
                    type="text"
                    className="form-control"
                    value={location}
                    onChange={e => setLocation(e.target.value)}
                    placeholder="e.g. Warangal"
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="auth-state" className="form-label">State</label>
                  <input
                    id="auth-state"
                    type="text"
                    className="form-control"
                    value={stateRegion}
                    onChange={e => setStateRegion(e.target.value)}
                    placeholder="e.g. Telangana"
                  />
                </div>
              </div>

              <div className="form-grid-2">
                <div className="form-group">
                  <label htmlFor="auth-phone" className="form-label">Phone (Optional)</label>
                  <input
                    id="auth-phone"
                    type="tel"
                    className="form-control"
                    value={phone}
                    onChange={e => setPhone(e.target.value)}
                    placeholder="+91 98XXXXXXXX"
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="auth-farmsize" className="form-label">Farm Size (Acres)</label>
                  <input
                    id="auth-farmsize"
                    type="number"
                    step="0.1"
                    min="0"
                    className="form-control"
                    value={farmSize}
                    onChange={e => setFarmSize(e.target.value)}
                    placeholder="e.g. 4.5"
                  />
                </div>
              </div>

              <div className="form-group">
                <span className="form-label">Preferred Crops</span>
                <div className="crop-checkbox-grid">
                  {SUPPORTED_CROPS.map(crop => (
                    <button
                      key={crop}
                      type="button"
                      className={`preset-chip ${preferredCrops.includes(crop) ? 'preset-chip-active' : ''}`}
                      onClick={() => toggleCrop(crop)}
                    >
                      {crop.charAt(0).toUpperCase() + crop.slice(1)}
                    </button>
                  ))}
                </div>
              </div>
            </>
          )}

          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? (
                <>
                  <div className="spinner" />
                  <span>{mode === 'login' ? 'Signing in...' : 'Creating account...'}</span>
                </>
              ) : (
                <>
                  <ShieldCheckIcon size={16} />
                  <span>{mode === 'login' ? 'Sign In' : 'Register Account'}</span>
                </>
              )}
            </button>
            {onCancel && (
              <button type="button" className="btn btn-secondary" onClick={onCancel}>
                Continue without signing in
              </button>
            )}
          </div>
        </form>

        <p className="auth-security-note">
          Passwords are salted and hashed with PBKDF2-HMAC-SHA256. Session tokens are stored only as SHA-256 digests and can be revoked on logout.
        </p>
      </div>
    </div>
  )
}
