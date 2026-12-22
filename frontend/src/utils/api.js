export const API_BASE = (import.meta.env && import.meta.env.VITE_API_BASE) || ''

const TOKEN_STORAGE_KEY = 'agriintel_auth_token'

export function getStoredToken() {
  try {
    return window.localStorage.getItem(TOKEN_STORAGE_KEY) || ''
  } catch {
    return ''
  }
}

export function setStoredToken(token) {
  try {
    if (token) {
      window.localStorage.setItem(TOKEN_STORAGE_KEY, token)
    } else {
      window.localStorage.removeItem(TOKEN_STORAGE_KEY)
    }
  } catch {
    // Ignore storage errors (private mode / restricted context).
  }
}

export function parseApiError(data, status) {
  if (data && data.detail) {
    if (typeof data.detail === 'string') return data.detail
    if (Array.isArray(data.detail)) {
      return data.detail
        .map(item => (typeof item === 'object' && item ? (item.msg || JSON.stringify(item)) : String(item)))
        .join('; ')
    }
    if (typeof data.detail === 'object') return JSON.stringify(data.detail)
  }
  return `Server error: HTTP ${status}`
}

export async function apiRequest(path, { method = 'GET', body, token, onUnauthorized } = {}) {
  const headers = {}
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json'
  }
  if (token) {
    headers.Authorization = `Bearer ${token}`
  }

  const res = await fetch(`${API_BASE}${path}`, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })

  let data = null
  try {
    data = await res.json()
  } catch {
    // Non-JSON response handled via status below.
  }

  if (!res.ok) {
    const message = parseApiError(data, res.status)
    if (res.status === 401 && typeof onUnauthorized === 'function') {
      onUnauthorized(message)
    }
    const err = new Error(message)
    err.status = res.status
    err.data = data
    throw err
  }

  return data
}

export function formatTimestamp(ts) {
  if (!ts) return '—'
  const date = new Date(ts)
  if (Number.isNaN(date.getTime())) return ts
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}
