import React from 'react'
import { SproutIcon, ShieldCheckIcon } from './Icons'

export default function Header({ activeTab, onTabChange, farmer, onOpenAuth, onLogout }) {
  const tabs = [
    { id: 'advisory', label: 'Advisory' },
    { id: 'irrigation', label: 'Irrigation Support' },
    { id: 'dashboard', label: 'Dashboard' },
    { id: 'profile', label: 'Profile' },
  ]

  return (
    <header className="app-header">
      <div className="header-left">
        <div className="brand-logo">
          <div className="brand-icon-wrapper">
            <SproutIcon size={22} className="brand-icon" />
          </div>
          <div className="brand-info">
            <div className="brand-title">
              Agri<span>Intel</span> AI
            </div>
            <div className="brand-subtitle">
              Precision Agricultural Advisory & Evidence Grounding Engine
            </div>
          </div>
        </div>
      </div>

      <nav className="header-nav" aria-label="Primary navigation">
        {tabs.map(tab => (
          <button
            key={tab.id}
            type="button"
            className={`header-nav-btn ${activeTab === tab.id ? 'header-nav-btn-active' : ''}`}
            onClick={() => onTabChange(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      <div className="header-right">
        {farmer ? (
          <div className="header-user-group">
            <div className="header-status-pill" title={farmer.email}>
              <ShieldCheckIcon size={14} className="text-emerald" />
              <span className="status-label">{farmer.full_name}</span>
            </div>
            <button type="button" className="btn btn-secondary btn-sm" onClick={onLogout}>
              Logout
            </button>
          </div>
        ) : (
          <div className="header-user-group">
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => onOpenAuth('login')}>
              Sign In
            </button>
            <button type="button" className="btn btn-primary btn-sm" onClick={() => onOpenAuth('register')}>
              Register
            </button>
          </div>
        )}
      </div>
    </header>
  )
}
