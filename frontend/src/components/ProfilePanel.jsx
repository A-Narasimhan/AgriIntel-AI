import React, { useState } from 'react'
import { apiRequest, formatTimestamp } from '../utils/api'
import { ShieldCheckIcon, AlertTriangleIcon, CheckCircleIcon } from './Icons'

const SUPPORTED_CROPS = ['rice', 'cotton', 'maize', 'groundnut', 'soybean']

export default function ProfilePanel({ token, farmer, onProfileUpdated, onUnauthorized }) {
  const [fullName, setFullName] = useState(farmer?.full_name || '')
  const [phone, setPhone] = useState(farmer?.phone || '')
  const [location, setLocation] = useState(farmer?.location || '')
  const [stateRegion, setStateRegion] = useState(farmer?.state || '')
  const [farmSize, setFarmSize] = useState(farmer?.farm_size_acres ?? '')
  const [preferredCrops, setPreferredCrops] = useState(farmer?.preferred_crops || [])
  const [saving, setSaving] = useState(false)
  const [profileMsg, setProfileMsg] = useState('')
  const [profileError, setProfileError] = useState('')

  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [pwSaving, setPwSaving] = useState(false)
  const [pwMsg, setPwMsg] = useState('')
  const [pwError, setPwError] = useState('')

  const toggleCrop = (crop) => {
    setPreferredCrops(prev => (prev.includes(crop) ? prev.filter(c => c !== crop) : [...prev, crop]))
  }

  const handleSaveProfile = async (e) => {
    e.preventDefault()
    setSaving(true)
    setProfileMsg('')
    setProfileError('')
    try {
      const payload = {
        full_name: fullName.trim(),
        phone: phone.trim(),
        location: location.trim(),
        state: stateRegion.trim(),
        preferred_crops: preferredCrops,
      }
      if (farmSize !== '' && !Number.isNaN(Number(farmSize))) {
        payload.farm_size_acres = Number(farmSize)
      }
      const updated = await apiRequest('/farmer/profile', {
        method: 'PUT',
        body: payload,
        token,
        onUnauthorized,
      })
      onProfileUpdated(updated)
      setProfileMsg('Profile updated successfully.')
    } catch (err) {
      setProfileError(err.message || 'Could not update profile.')
    } finally {
      setSaving(false)
    }
  }

  const handleChangePassword = async (e) => {
    e.preventDefault()
    setPwSaving(true)
    setPwMsg('')
    setPwError('')
    try {
      const res = await apiRequest('/farmer/change-password', {
        method: 'POST',
        body: { current_password: currentPassword, new_password: newPassword },
        token,
        onUnauthorized,
      })
      setPwMsg(res.message || 'Password updated.')
      setCurrentPassword('')
      setNewPassword('')
    } catch (err) {
      setPwError(err.message || 'Could not update password.')
    } finally {
      setPwSaving(false)
    }
  }

  return (
    <main className="dashboard-main">
      <div className="profile-grid">
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Farmer Profile</h2>
            <span className="badge badge-neutral">{farmer?.email}</span>
          </div>

          {profileMsg && (
            <div className="inline-alert inline-alert-success">
              <CheckCircleIcon size={15} className="text-emerald" />
              <span>{profileMsg}</span>
            </div>
          )}
          {profileError && (
            <div className="inline-alert inline-alert-error" role="alert">
              <AlertTriangleIcon size={15} className="text-rose" />
              <span>{profileError}</span>
            </div>
          )}

          <form onSubmit={handleSaveProfile} className="query-form">
            <div className="form-group">
              <label htmlFor="prof-name" className="form-label">Full Name</label>
              <input
                id="prof-name"
                type="text"
                className="form-control"
                value={fullName}
                onChange={e => setFullName(e.target.value)}
                required
                minLength={2}
              />
            </div>

            <div className="form-grid-2">
              <div className="form-group">
                <label htmlFor="prof-phone" className="form-label">Phone</label>
                <input
                  id="prof-phone"
                  type="tel"
                  className="form-control"
                  value={phone}
                  onChange={e => setPhone(e.target.value)}
                />
              </div>
              <div className="form-group">
                <label htmlFor="prof-farmsize" className="form-label">Farm Size (Acres)</label>
                <input
                  id="prof-farmsize"
                  type="number"
                  step="0.1"
                  min="0"
                  className="form-control"
                  value={farmSize}
                  onChange={e => setFarmSize(e.target.value)}
                />
              </div>
            </div>

            <div className="form-grid-2">
              <div className="form-group">
                <label htmlFor="prof-location" className="form-label">Default Location</label>
                <input
                  id="prof-location"
                  type="text"
                  className="form-control"
                  value={location}
                  onChange={e => setLocation(e.target.value)}
                  placeholder="e.g. Warangal"
                />
              </div>
              <div className="form-group">
                <label htmlFor="prof-state" className="form-label">State</label>
                <input
                  id="prof-state"
                  type="text"
                  className="form-control"
                  value={stateRegion}
                  onChange={e => setStateRegion(e.target.value)}
                  placeholder="e.g. Telangana"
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

            <div className="form-actions">
              <button type="submit" className="btn btn-primary" disabled={saving}>
                {saving ? 'Saving Profile...' : 'Save Profile'}
              </button>
            </div>
          </form>

          <p className="field-hint" style={{ marginTop: '1rem' }}>
            Account created: {formatTimestamp(farmer?.created_at)} · Last updated: {formatTimestamp(farmer?.updated_at)}
          </p>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title-group">
              <ShieldCheckIcon size={18} className="card-icon text-emerald" />
              <h2 className="card-title">Security & Password</h2>
            </div>
          </div>

          {pwMsg && (
            <div className="inline-alert inline-alert-success">
              <CheckCircleIcon size={15} className="text-emerald" />
              <span>{pwMsg}</span>
            </div>
          )}
          {pwError && (
            <div className="inline-alert inline-alert-error" role="alert">
              <AlertTriangleIcon size={15} className="text-rose" />
              <span>{pwError}</span>
            </div>
          )}

          <form onSubmit={handleChangePassword} className="query-form">
            <div className="form-group">
              <label htmlFor="pw-current" className="form-label">Current Password</label>
              <input
                id="pw-current"
                type="password"
                className="form-control"
                value={currentPassword}
                onChange={e => setCurrentPassword(e.target.value)}
                required
                autoComplete="current-password"
              />
            </div>

            <div className="form-group">
              <label htmlFor="pw-new" className="form-label">New Password</label>
              <input
                id="pw-new"
                type="password"
                className="form-control"
                value={newPassword}
                onChange={e => setNewPassword(e.target.value)}
                placeholder="Min 8 characters with letters & numbers"
                required
                minLength={8}
                autoComplete="new-password"
              />
            </div>

            <div className="form-actions">
              <button type="submit" className="btn btn-secondary" disabled={pwSaving}>
                {pwSaving ? 'Updating Password...' : 'Update Password'}
              </button>
            </div>
          </form>

          <p className="auth-security-note">
            Updating your password automatically revokes all other active login tokens while keeping your current session signed in.
          </p>
        </div>
      </div>
    </main>
  )
}
