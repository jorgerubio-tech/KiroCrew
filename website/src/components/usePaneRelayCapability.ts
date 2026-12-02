/**
 * Mint and renew a pane-relay capability for each warm crew (RFC
 * rfc-remote-crew-pane-relay), extracted from InstancesViewport so the viewport
 * stays under the file-size cap. The capability goes into `warm[id]` so the
 * viewport's `srcFor` switches the pane onto the relay URL and the iframe mounts.
 *
 * Three things this gets right, each a review finding:
 *
 *  1. Per-attempt independence. A single shared cancel flag used to abort an
 *     in-flight mint for an UNRELATED pane on every `warm` change, stranding it.
 *     Each mint now guards itself with a per-id in-flight set and commits only if
 *     the warm entry it was minted for is still the same generation (same port).
 *  2. Generation binding. A capability is bound to one forward generation; the
 *     gateway rebuilds the forward on a NEW port, invalidating the old
 *     capability. The port it was minted against is recorded, and a re-mint fires
 *     when the warm port no longer matches, so a rebuilt forward never leaves a
 *     dead capability (which the relay 404s and the pane never recovers from).
 *  3. Renewal. The capability is short-lived; a long-lived visible pane would
 *     outlive it and 404 on its next request or a remount. It is renewed a minute
 *     before the recorded deadline (a tick drives the re-check), so the
 *     capability is replaced under the pane before it dies.
 *
 * A refusal (relay off, forward down) leaves no capability, so the pane stays
 * unmounted and the viewport's card explains; the attempt is not retried in a
 * tight loop because an in-flight id is skipped and a committed one is only
 * re-minted on staleness or near-expiry, never every render.
 */
import { useCallback, useEffect, useRef, useState, type MutableRefObject } from 'react'

import { api } from '../api/client'
import { readPaneSlot } from '../lib/paneLastSlot'
import { setWarm, type WarmConn } from '../store/instancesSlice'
import type { AppDispatch } from '../store'

// A pane-relay capability is short-lived (minted with `expires_in_secs`). Renew it
// this many ms BEFORE its deadline so a long-lived, visible pane never issues a
// request on a dead capability (which the relay 404s). Also the cadence at which
// the mint effect re-checks every warm pane's capability freshness.
const RELAY_CAP_RENEW_LEAD_MS = 60_000
const RELAY_CAP_RENEW_TICK_MS = 30_000

/**
 * Drive the mint/renewal effect. Takes the viewport's own warm map, a ref to it
 * (so a mid-flight commit reads the latest generation), the relay-available gate,
 * and the store dispatch. Owns its in-flight set and renewal tick internally.
 */
export interface PaneRelayHandles {
  /** Whether the pane with this id loads through the relay (hub origin, opaque
   *  sandbox) rather than its loopback forward port. Reads the refs, so the
   *  long-lived message listener is never pinned to a stale snapshot. */
  isRelayPaneId: (id: string) => boolean
  /** The targetOrigin a DOWNWARD post (parent -> pane) must use. A DIRECT pane is
   *  posted to at its exact loopback port -- never a wildcard, so a message cannot
   *  leak to an unintended same-origin frame. A RELAY pane is an OPAQUE-origin
   *  sandbox (CSP `sandbox` with no `allow-same-origin`), which has no tuple origin
   *  to target: the only valid targetOrigin is '*'. That is safe because every
   *  downward post is sent to ONE specific iframe's contentWindow (resolved by
   *  source identity), so '*' reaches only that frame, not a broadcast -- exactly
   *  the case the postMessage spec means '*' for. */
  paneTargetOrigin: (id: string, port: number) => string
}

export function usePaneRelayCapability(
  warm: Record<string, WarmConn>,
  warmRef: MutableRefObject<Record<string, WarmConn>>,
  paneRelayAvailable: boolean,
  dispatch: AppDispatch,
): PaneRelayHandles {
  const mintInFlightRef = useRef<Set<string>>(new Set())
  const [relayRenewTick, setRelayRenewTick] = useState(0)
  // `paneRelayAvailable` mirrored into a ref so the returned handles (read by the
  // viewport's long-lived message listener) see the current value without the
  // listener being torn down and re-added on each change.
  const availableRef = useRef(paneRelayAvailable)
  availableRef.current = paneRelayAvailable
  const isRelayPaneId = useCallback(
    (id: string): boolean => availableRef.current && !!warmRef.current[id]?.relayCapability,
    [warmRef],
  )
  const paneTargetOrigin = useCallback(
    (id: string, port: number): string =>
      isRelayPaneId(id) ? '*' : `${window.location.protocol}//${window.location.hostname}:${port}`,
    [isRelayPaneId],
  )

  // A periodic tick re-runs the mint effect so a capability nearing expiry is
  // renewed even when nothing else about `warm` changes.
  useEffect(() => {
    if (!paneRelayAvailable) return
    const t = window.setInterval(() => setRelayRenewTick(n => n + 1), RELAY_CAP_RENEW_TICK_MS)
    return () => window.clearInterval(t)
  }, [paneRelayAvailable])

  useEffect(() => {
    if (!paneRelayAvailable) {
      mintInFlightRef.current.clear()
      return
    }
    const now = Date.now()
    for (const id of Object.keys(warm)) {
      const w = warm[id]
      if (!w) continue
      // Fresh enough: a capability exists, was minted for THIS port (generation),
      // and is not within the renewal lead of its deadline. Leave it alone.
      const fresh =
        !!w.relayCapability &&
        w.relayCapabilityPort === w.port &&
        (w.relayCapabilityExpiresAt ?? 0) - now > RELAY_CAP_RENEW_LEAD_MS
      if (fresh || mintInFlightRef.current.has(id)) continue
      mintInFlightRef.current.add(id)
      const mintedForPort = w.port
      const slot = readPaneSlot(id) || undefined
      // RENEW an existing capability for the same generation (carries the
      // original one-hour hard deadline forward on the server, so a long-open
      // pane cannot extend relay authority by renewing); otherwise MINT a fresh
      // one (first open, or a rebuilt forward on a new port). A renewal refused
      // because the hard deadline passed (or the capability lapsed) falls back to
      // a mint, which the server allows only while the forward is up.
      const canRenew = !!w.relayCapability && w.relayCapabilityPort === w.port
      const request = canRenew
        ? api
            .renewPaneRelayCapability(id, w.relayCapability as string)
            .catch(() => api.mintPaneRelayCapability(id, slot))
        : api.mintPaneRelayCapability(id, slot)
      void request.then(
        res => {
          mintInFlightRef.current.delete(id)
          if (!res?.capability) return
          const cur = warmRef.current[id]
          // Commit only if the pane is still the SAME generation this request
          // targeted. A forward rebuilt mid-flight (new port) makes this
          // capability stale before it lands; dropping it lets the next pass mint
          // against the new generation rather than writing a dead capability.
          if (!cur || cur.port !== mintedForPort) return
          dispatch(
            setWarm({
              id,
              conn: {
                ...cur,
                relayCapability: res.capability,
                relayCapabilityPort: mintedForPort,
                relayCapabilityExpiresAt: Date.now() + res.expires_in_secs * 1000,
              },
            }),
          )
        },
        () => {
          // Relay off or forward down: no capability, pane stays unmounted. Clear
          // the in-flight mark so a later tick (or reconnect) can try again.
          mintInFlightRef.current.delete(id)
        },
      )
    }
  }, [paneRelayAvailable, warm, relayRenewTick, warmRef, dispatch])

  return { isRelayPaneId, paneTargetOrigin }
}
