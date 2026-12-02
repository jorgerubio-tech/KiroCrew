/**
 * Regression tests for the Dev Fleet API client's error shape.
 *
 * A refusal is not always a failure to report: the sync single-flight 409 names
 * the run already in flight, and the page attaches its progress stepper to it.
 * The client used to throw a bare Error carrying only the response TEXT, which
 * left the caller with nothing to branch on and put a raw JSON blob in a toast.
 * It now raises the dashboard's own `ApiError`, so there is one error shape
 * rather than a Dev-Fleet-only second spelling of it.
 */
import { describe, it, expect, afterEach, vi } from 'vitest'
import * as api from './devFleetApi'
import { ApiError } from '../../api/client'

afterEach(() => { vi.restoreAllMocks() })

function mockResponse(body: string, status: number) {
  vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(body, { status }))
}

async function failureOf(call: Promise<unknown>): Promise<ApiError> {
  return call.then(
    () => { throw new Error('expected the request to throw') },
    (e: ApiError) => e,
  )
}

describe('devFleetApi error shape', () => {
  it('raises an ApiError carrying the status and raw body for a 409 refusal', async () => {
    const wire = JSON.stringify({ ok: false, error: 'sync already running', run_id: 'run-99' })
    mockResponse(wire, 409)
    const err = await failureOf(api.post('/sync', {}))
    expect(err).toBeInstanceOf(ApiError)
    expect(err.status).toBe(409)
    // The body survives verbatim, which is how the caller reads `run_id`.
    expect(JSON.parse(err.body).run_id).toBe('run-99')
    // The human sentence, not the wire JSON -- this string reaches a toast.
    expect(err.message).toBe('sync already running')
  })

  it('falls back to the raw text when the body is not JSON', async () => {
    mockResponse('upstream refused the connection', 502)
    const err = await failureOf(api.get('/fleet'))
    expect(err.status).toBe(502)
    expect(err.message).toBe('upstream refused the connection')
  })

  it('says an edge HTML 502 page is temporary rather than showing its markup', async () => {
    mockResponse('<html>502 Bad Gateway</html>', 502)
    const err = await failureOf(api.get('/fleet'))
    expect(err.status).toBe(502)
    expect(err.message).toBe('The server is temporarily unavailable (HTTP 502)')
    // The page itself stays readable for diagnostics.
    expect(err.body).toContain('502 Bad Gateway')
  })

  it('falls back to the status when the body is empty', async () => {
    mockResponse('', 500)
    const err = await failureOf(api.get('/fleet'))
    expect(err.message).toBe('HTTP 500')
  })

  it('returns the parsed body on success', async () => {
    mockResponse(JSON.stringify({ ok: true, run_id: 'run-1' }), 200)
    await expect(api.post('/sync', {})).resolves.toEqual({ ok: true, run_id: 'run-1' })
  })
})

describe('devFleetApi namespaces', () => {
  // A pod token and the release worktree are served by the GATEWAY process, not
  // the sandboxed backend. `postGateway` must therefore aim at
  // `/api/apps/dev-fleet/...` while everything else keeps the reverse-proxied
  // `/apps/dev-fleet/api/...`. A regression here would put the request back on
  // a route the backend does not serve (404) -- or, worse, one it should not.
  it('postGateway targets the in-gateway namespace', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(() =>
      Promise.resolve(new Response('{"ok":true}', { status: 200 })),
    )
    await api.postGateway('/pod-token', { name: 'feat' })
    await api.postGateway('/create-release-worktree', {})
    const urls = spy.mock.calls.map((c) => (typeof c[0] === 'string' ? c[0] : (c[0] as Request).url))
    expect(urls).toEqual(['/api/apps/dev-fleet/pod-token', '/api/apps/dev-fleet/create-release-worktree'])
    expect(api.GATEWAY_BASE).toBe('/api/apps/dev-fleet')
  })

  // Make live and Restart are the gateway's own routes, which name no app: the
  // cutover is core's, owner only, and the restart is the one Settings → About uses.
  it('postHost sends Make live and Restart to the gateway routes, with no app namespace', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(() =>
      Promise.resolve(new Response('{"ok":true}', { status: 200 })),
    )
    await api.postHost(api.CUTOVER_PATH, { path: '/wt' })
    await api.postHost(api.RESTART_PATH, {})
    const calls = spy.mock.calls.map((c) => [c[0], (c[1] as RequestInit).method, (c[1] as RequestInit).body])
    expect(calls).toEqual([
      ['/api/gateway/live-target/cutover', 'POST', '{"path":"/wt"}'],
      ['/api/restart', 'POST', '{}'],
    ])
  })

  it('post keeps the reverse-proxied backend namespace', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{"ok":true}', { status: 200 }))
    await api.post('/sync', {})
    expect(spy.mock.calls[0][0]).toBe('/apps/dev-fleet/api/sync')
  })
})

describe('devFleetApi restartState', () => {
  // `POST /api/restart` names no start identity and takes no removal lease into
  // account, so a restart reads both from the backend's health first.
  it('reads the start identity and the restart refusal the backend reports', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ status: 'ok', start_id: '12345', restart_refusal: 'a worktree removal is in progress' }), { status: 200 }),
    )
    await expect(api.restartState()).resolves.toEqual({ startId: '12345', refusal: 'a worktree removal is in progress' })
    expect(spy.mock.calls[0][0]).toBe('/apps/dev-fleet/api/health')
  })

  it('is empty when the backend reports neither or cannot be read', async () => {
    mockResponse(JSON.stringify({ status: 'ok', start_id: null, restart_refusal: null }), 200)
    await expect(api.restartState()).resolves.toEqual({ startId: null, refusal: null })
    vi.restoreAllMocks()
    mockResponse('backend gone', 502)
    await expect(api.restartState()).resolves.toEqual({ startId: null, refusal: null })
  })
})

describe('devFleetApi behind an interposed access proxy', () => {
  const CHALLENGE_PAGE = '<!DOCTYPE html><html><body><h1>Access Required</h1>'
    + '<p><a href="https://gate.example/login">Sign in</a></p></body></html>'

  it('names the proxy rather than answering the bare status', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(CHALLENGE_PAGE, { status: 403, headers: { 'content-type': 'text/html; charset=UTF-8' } }),
    )
    const err = await failureOf(api.get('/state'))
    expect(err.message).not.toMatch(/^HTTP 403$/)
    expect(err.message).toMatch(/access proxy/i)
    expect(err.edgeChallenge).toBe(true)
  })
})
