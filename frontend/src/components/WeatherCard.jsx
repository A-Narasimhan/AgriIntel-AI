import React from 'react'
import {
  ThermometerIcon,
  DropletIcon,
  CloudRainIcon,
  WindIcon,
  MapPinIcon,
  CalendarIcon,
  InfoIcon,
  SunIcon,
  AlertTriangleIcon,
} from './Icons'

const SPRAY_BADGE_MAP = {
  favorable: { label: 'Spray: Relatively calm', className: 'badge-emerald' },
  caution_wind: { label: 'Spray: Wind caution', className: 'badge-amber' },
  avoid_rain: { label: 'Spray: Avoid (rain risk)', className: 'badge-rose' },
  unknown: { label: 'Spray: Unverified', className: 'badge-neutral' },
}

export default function WeatherCard({ weather, weatherReason }) {
  if (!weather || weather.is_available !== true) {
    const isSkipped = weather?.weather_policy === 'skipped_not_relevant'
    const isMissingLocation = weather?.weather_policy === 'location_missing'
    const unavailableLabel = isSkipped
      ? 'Skipped (Intent-Aware)'
      : isMissingLocation
        ? 'Location Required'
        : weather?.is_available === false
          ? 'Unavailable'
          : 'Not returned'

    return (
      <div className="card weather-card">
        <div className="card-header">
          <div className="card-title-group">
            <MapPinIcon size={16} className="card-icon text-muted" />
            <h3 className="card-title">Weather Information</h3>
          </div>
          <span className={`badge ${isSkipped ? 'badge-blue' : 'badge-neutral'}`}>{unavailableLabel}</span>
        </div>
        <div className="weather-fallback-box">
          <InfoIcon size={16} className="fallback-icon" />
          <p className="fallback-text">
            {weather?.relevance_reason || weatherReason || weather?.note || 'Weather information is unavailable for this advisory.'}
          </p>
        </div>
        {weather?.disease_diagnosis_disclaimer && (
          <div className="weather-disease-disclaimer">
            <AlertTriangleIcon size={14} className="text-amber" />
            <span>{weather.disease_diagnosis_disclaimer}</span>
          </div>
        )}
      </div>
    )
  }

  const sprayMeta = weather.spray_suitability ? SPRAY_BADGE_MAP[weather.spray_suitability] : null

  return (
    <div className="card weather-card">
      <div className="card-header">
        <div className="card-title-group">
          <MapPinIcon size={16} className="card-icon text-emerald" />
          <h3 className="card-title">
            {weather.location ? `Meteorological Context — ${weather.location}` : 'Weather Information'}
          </h3>
        </div>
        <div className="weather-header-badges">
          {sprayMeta && <span className={`badge ${sprayMeta.className}`}>{sprayMeta.label}</span>}
          <div className="badge badge-emerald">
            <span className="status-indicator-dot dot-live" />
            <span>Open-Meteo Live</span>
          </div>
        </div>
      </div>

      {(weather.relevance_reason || weatherReason) && (
        <p className="weather-relevance-note">{weather.relevance_reason || weatherReason}</p>
      )}

      <div className="weather-metrics-grid">
        {weather.temperature != null && (
          <div className="metric-tile">
            <div className="metric-header">
              <ThermometerIcon size={15} className="metric-icon text-emerald" />
              <span className="metric-label">Temperature</span>
            </div>
            <div className="metric-value">
              {weather.temperature}
              <span className="metric-unit">°C</span>
            </div>
          </div>
        )}

        {weather.humidity != null && (
          <div className="metric-tile">
            <div className="metric-header">
              <DropletIcon size={15} className="metric-icon text-blue" />
              <span className="metric-label">Humidity</span>
            </div>
            <div className="metric-value">
              {weather.humidity}
              <span className="metric-unit">%</span>
            </div>
          </div>
        )}

        {weather.precipitation != null && (
          <div className="metric-tile">
            <div className="metric-header">
              <CloudRainIcon size={15} className="metric-icon text-blue" />
              <span className="metric-label">Precipitation</span>
            </div>
            <div className="metric-value">
              {weather.precipitation}
              <span className="metric-unit">mm</span>
            </div>
          </div>
        )}

        {weather.wind_speed != null && (
          <div className="metric-tile">
            <div className="metric-header">
              <WindIcon size={15} className="metric-icon text-muted" />
              <span className="metric-label">Wind Velocity</span>
            </div>
            <div className="metric-value">
              {weather.wind_speed}
              <span className="metric-unit">km/h</span>
            </div>
          </div>
        )}
      </div>

      {weather.spray_advisory && (
        <div className={`inline-alert ${weather.spray_suitability === 'favorable' ? 'inline-alert-success' : 'inline-alert-warn'}`}>
          <InfoIcon size={15} />
          <span>{weather.spray_advisory}</span>
        </div>
      )}

      {weather.forecast_days?.length > 0 && (
        <div className="forecast-days-grid">
          {weather.forecast_days.map(day => (
            <div key={day.date} className="forecast-day-tile">
              <div className="forecast-day-date">{day.date}</div>
              <div className="forecast-day-row">
                <span>Temp</span>
                <strong>{day.temp_min ?? '—'}° – {day.temp_max ?? '—'}°C</strong>
              </div>
              <div className="forecast-day-row">
                <span>Rain</span>
                <strong>
                  {day.precipitation_sum ?? '—'} mm
                  {day.precipitation_probability_max != null ? ` (${day.precipitation_probability_max}%)` : ''}
                </strong>
              </div>
              {day.wind_speed_max != null && (
                <div className="forecast-day-row">
                  <span>Max Wind</span>
                  <strong>{day.wind_speed_max} km/h</strong>
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      <div className="weather-footer">
        <p className="field-hint">
          Live weather context is separate from the agricultural knowledge-base evidence and does not create crop recommendations.
        </p>
        {weather.condition && (
          <div className="weather-condition-pill">
            <SunIcon size={14} className="condition-icon text-amber" />
            <span>Condition: {weather.condition}</span>
          </div>
        )}

        {weather.forecast_summary && (
          <div className="weather-forecast-callout">
            <CalendarIcon size={15} className="forecast-icon text-emerald" />
            <span className="forecast-text">{weather.forecast_summary}</span>
          </div>
        )}
      </div>

      {weather.disease_diagnosis_disclaimer && (
        <div className="weather-disease-disclaimer">
          <AlertTriangleIcon size={14} className="text-amber" />
          <span>{weather.disease_diagnosis_disclaimer}</span>
        </div>
      )}
    </div>
  )
}
