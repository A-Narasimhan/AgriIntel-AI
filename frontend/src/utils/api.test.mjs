import assert from 'node:assert/strict'
import { describe, it, afterEach } from 'node:test'
import { apiRequest, parseApiError } from './api.js'

const originalFetch = globalThis.fetch

afterEach(() => {
  globalThis.fetch = originalFetch
})

describe('parseApiError', () => {
  it('extracts string, array, and object detail messages', () => {
    assert.equal(parseApiError({ detail: 'Invalid email or password.' }, 401), 'Invalid email or password.')
    assert.equal(
      parseApiError({ detail: [{ msg: 'Field required' }, { msg: 'Too short' }] }, 422),
      'Field required; Too short',
    )
    assert.equal(parseApiError({ detail: { code: 'ERR' } }, 400), '{"code":"ERR"}')
    assert.equal(parseApiError(null, 502), 'Server error: HTTP 502')
  })
})

describe('apiRequest error & unauthorized handling', () => {
  it('triggers onUnauthorized with message on 401 expired-token responses', async () => {
    let capturedMessage = null
    globalThis.fetch = async () => ({
      ok: false,
      status: 401,
      json: async () => ({ detail: 'Authentication token has expired. Please log in again.' }),
    })

    await assert.rejects(
      () => apiRequest('/farmer/dashboard', {
        token: 'expired-tok',
        onUnauthorized: (msg) => { capturedMessage = msg },
      }),
      (err) => err.status === 401 && err.message.includes('expired'),
    )
    assert.equal(capturedMessage, 'Authentication token has expired. Please log in again.')
  })

  it('handles 500 non-JSON API failures without calling onUnauthorized', async () => {
    let unauthorizedCalled = false
    globalThis.fetch = async () => ({
      ok: false,
      status: 500,
      json: async () => { throw new SyntaxError('Unexpected token') },
    })

    await assert.rejects(
      () => apiRequest('/farmer/profile', {
        token: 'valid-tok',
        onUnauthorized: () => { unauthorizedCalled = true },
      }),
      (err) => err.status === 500 && err.message === 'Server error: HTTP 500',
    )
    assert.equal(unauthorizedCalled, false)
  })

  it('propagates network TypeError failures cleanly', async () => {
    globalThis.fetch = async () => {
      throw new TypeError('Failed to fetch')
    }

    await assert.rejects(
      () => apiRequest('/farmer/interactions', { token: 'valid-tok' }),
      (err) => err instanceof TypeError && err.message === 'Failed to fetch',
    )
  })
})
