/**
 * The pane relay consumer (RFC rfc-remote-crew-pane-relay): on a NON-loopback
 * origin with the relay on, a remote crew's pane loads from the hub's own origin
 * under `/instance-pane/<capability>/` instead of the loopback forward port. On a
 * loopback origin, or with the relay off, nothing changes.
 *
 * Not the peer relay-client "Relay Crew Panes" -- a different subsystem.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { act, waitFor } from '@testing-library/react'

import { renderWithProviders, createTestStore } from './helpers'
import InstancesViewport from '../components/InstancesViewport'

vi.mock('../lib/electron', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../lib/electron')>()),
  isElectron: () => true,
}))
vi.mock('../lib/embedded', () => ({ isEmbeddedPane: vi.fn(() => false) }))

vi.mock('../api/client', () => ({
  ApiError: class ApiError extends Error {
    status: number
    constructor(status: number, message: string) { super(message); this.status = status }
  },
  api: {
    listInstances: vi.fn(),
    connectInstance: vi.fn().mockResolvedValue({ state: 'connected', local_port: 7778, token: 'tok' }),
    disconnectInstance: vi.fn().mockResolvedValue({}),
    refreshInstanceToken: vi.fn().mockResolvedValue({ state: 'connected', local_port: 7778, token: 'tok' }),
    mintPaneRelayCapability: vi.fn(),
  },
}))
import { api } from '../api/client'

const TUNNEL_HOST = 'dash.example'

function setHostname(hostname: string, protocol = 'https:') {
  // jsdom's window.location is read-only; redefine it for the test.
  Object.defineProperty(window, 'location', {
    configurable: true,
    value: { ...window.location, hostname, protocol, host: hostname, origin: `${protocol}//${hostname}` },
  })
}

const LIST_WITH_RELAY = (paneRelay: boolean) => ({
  instances: [
    {
      id: 'cd-1', name: 'Cloud One', ssh_host: 'cd-1-alias', remote_port: 7777, local_port: 7778,
      ttl: '20h', remote_bin: '',
      status: { instance_id: 'cd-1', state: 'connected', local_port: 7778, remote_port: 7777 },
    },
  ],
  warm_set_cap: 5,
  pane_relay: paneRelay,
})

function storeWithWarmCd1() {
  return createTestStore({
    instances: { warm: { 'cd-1': { port: 7778, token: 'tok' } }, activeId: 'cd-1', mru: ['cd-1'], unread: {}, ready: {} },
  })
}

const origLocation = window.location

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(api.mintPaneRelayCapability).mockResolvedValue({
    capability: 'cap-test', expires_in_secs: 900, hard_expires_in_secs: 3600,
  })
})

afterEach(() => {
  Object.defineProperty(window, 'location', { configurable: true, value: origLocation })
})

describe('InstancesViewport pane relay consumer', () => {
  it('loads the pane through the relay path on a non-loopback origin with the relay on', async () => {
    setHostname(TUNNEL_HOST)
    vi.mocked(api.listInstances).mockResolvedValue(LIST_WITH_RELAY(true))
    renderWithProviders(<InstancesViewport />, { store: storeWithWarmCd1() })

    // The mint is called for the warm crew, and the iframe loads the relay URL.
    await waitFor(() => expect(api.mintPaneRelayCapability).toHaveBeenCalledWith('cd-1', undefined))
    const frame = await waitFor(() => {
      const el = document.querySelector('iframe') as HTMLIFrameElement | null
      expect(el).not.toBeNull()
      return el as HTMLIFrameElement
    })
    const src = frame.getAttribute('src') || ''
    expect(src.startsWith('/instance-pane/cap-test/')).toBe(true)
    // No loopback URL and no token: the hub holds the remote session.
    expect(src).not.toContain('http://')
    expect(src).not.toContain('token=')
  })

  it('keeps the loopback pane byte-identical on a loopback origin', async () => {
    setHostname('localhost', 'http:')
    vi.mocked(api.listInstances).mockResolvedValue(LIST_WITH_RELAY(true))
    renderWithProviders(<InstancesViewport />, { store: storeWithWarmCd1() })

    const frame = await waitFor(() => {
      const el = document.querySelector('iframe') as HTMLIFrameElement | null
      expect(el).not.toBeNull()
      return el as HTMLIFrameElement
    })
    expect(frame.getAttribute('src')).toBe('http://localhost:7778/?token=tok')
    // On loopback the relay is never used, so no capability is minted.
    expect(api.mintPaneRelayCapability).not.toHaveBeenCalled()
  })

  it('does not mint or mount when the relay is off on a non-loopback origin', async () => {
    setHostname(TUNNEL_HOST)
    vi.mocked(api.listInstances).mockResolvedValue(LIST_WITH_RELAY(false))
    renderWithProviders(<InstancesViewport />, { store: storeWithWarmCd1() })

    // Let the query resolve and effects settle inside act, so a late state update
    // does not trip the act-warning gate. The relay is off, so no mint, no iframe.
    await waitFor(() => expect(api.listInstances).toHaveBeenCalled())
    await act(async () => { await Promise.resolve() })
    expect(api.mintPaneRelayCapability).not.toHaveBeenCalled()
    expect(document.querySelector('iframe')).toBeNull()
  })
})
