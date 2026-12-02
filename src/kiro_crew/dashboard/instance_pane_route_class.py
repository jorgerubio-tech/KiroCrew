"""Which remote routes a relayed pane may reach -- a positive allowlist by
classification, not a denylist.

The relay forwards each pane request on the hub's manager-held remote session,
which outlives the 15-minute capability. So a route that MINTS a credential (a
login link, a QR, a token, a new remote session) must never be reachable through a
capability: its minted credential would outlive the capability's expiry, peer pin
and forward-generation bounds. A denylist of such routes was rejected in review --
a new minting route added to the remote would inherit the manager credential until
someone extended the list.

Instead every route carries a CLASS, and the default is DENY:

* ``ALLOW`` -- the surface a pane legitimately reads and writes: the SPA shell and
  its relative assets, the read/stream APIs the pane uses, and the WebSocket.
* ``DENY_CREDENTIAL`` -- a route that mints or returns a credential or opens a
  session. Named so the refusal audit says why, and so a test can assert the set
  is non-empty and every member is a real route.
* ``DENY_OTHER`` -- every other route, and anything not classified at all.

:func:`classify` resolves an incoming forward path to the matching registered
route and returns its class; an unresolved or unclassified path is ``DENY_OTHER``.
The hub and the remote run the same ``kiro_crew`` code, so the hub's own router is
the authority for what routes exist and what shape each has. ``test_pane_route_
class.py`` pins the table against the live router: a route the router serves that
is in neither ALLOW nor DENY_CREDENTIAL fails the test, so a new route -- minting
or not -- cannot be relayed until a human classifies it (and until then it is
denied at runtime, the safe direction).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from kiro_crew.dashboard.instance_pane_allow_data import PANE_ALLOW_ROUTES


class PaneRouteClass(Enum):
    ALLOW = "allow"
    DENY_CREDENTIAL = "deny-credential"
    DENY_OTHER = "deny-other"


#: The pane's forwarded surface, as ``(METHOD, canonical)`` the hub's router reports.
#: ``*`` matches any method the relay forwards. Canonical patterns use aiohttp's
#: ``{name}`` / ``{name:regex}`` tokens exactly as the router stores them.
#:
#: Derived from RFC ``rfc-remote-crew-pane-relay`` section 6.2 -- what the dashboard
#: SPA fetches when it runs as a pane: the shell page, its hashed assets, the
#: read/stream APIs and the WebSocket. A pane is a full dashboard, so the API surface
#: is broad; the credential-minting routes are carved into ``DENY_CREDENTIAL`` below
#: and are NOT in this set.
#:
#: The static shell/asset/WebSocket surface a pane needs, which is not under
#: ``/api`` and so is not in the SPA-derived ``/api`` set below. The SPA shell page
#: and its client-side router paths all resolve through the catch-all name route.
_ALLOW_SHELL: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/"),
        ("GET", "/{name}"),
        ("GET", "/assets/{tail}"),
        ("GET", "/sprites/{tail}"),
        ("GET", "/fonts/{tail}"),
        ("GET", "/vendor/{tail}"),
        ("GET", "/app-assets/{tail}"),
        # The dashboard WebSockets a pane opens (not under the SPA's /api fetch
        # scrape, since a WebSocket is constructed, not fetched).
        ("GET", "/api/ws"),
        ("GET", "/api/ws/stt"),
        ("GET", "/api/ws/terminal/{session_id}"),
        # DOM / navigation URLs the SPA loads but does NOT reach through a `fetch`
        # call site, so the SPA-call-site derivation misses them. Each SERVES
        # content the pane renders (a stashed document in an iframe, a stashed
        # download, a theme's CSS/image assets), never mints a credential:
        #  - the sandbox-doc and artifact-download tokens are per-document,
        #    in-memory, 15-minute VIEW tokens the pane itself created through the
        #    ALLOW'd POST, scoped to that one stashed doc (read-only), not a durable
        #    credential that outlives the pane;
        #  - the theme asset/overlay/topbar GETs serve CSS and images;
        #  - /api/theme/boot returns display preferences the shell reads at boot.
        # Without these the pane renders artifact/widget previews, downloads and
        # custom themes as relay 404s.
        ("GET", "/sandbox-doc/{doc_id}/{token}"),
        ("GET", "/api/artifact-downloads/{doc_id}"),
        ("GET", "/api/theme/{slug}/assets/{path}"),
        ("GET", "/api/theme/{slug}/overlay/{id}"),
        ("GET", "/api/theme/{slug}/topbar/{mode}"),
        ("GET", "/api/theme/boot"),
    }
)

#: Routes that mint, return, or manage a credential, secret, invite, OAuth grant
#: or session. Reached through a capability, each would hand the holder access
#: PAST the capability's 15-minute / peer / generation bounds -- a minted hook
#: bearer, a returned secret value, an SSM/Tailscale invite, or an OAuth token all
#: outlive the pane. So none may be relayed, even though the SPA calls them: the
#: pane is a dashboard, but a RELAYED pane is a capability holder, not the owner.
#:
#: This set is checked BEFORE ``_ALLOW`` in :func:`classify`, and the pinning test
#: asserts the two sets are DISJOINT, so a credential route can never sit in both.
#: ``{id}`` etc. are the router's own token names. Grouped by subsystem so a new
#: minting route lands beside its siblings when a human classifies it.
_DENY_CREDENTIAL: frozenset[tuple[str, str]] = frozenset(
    {
        # Mobile / instance session and token mints (the original set).
        ("POST", "/api/auth/mobile-link"),
        ("POST", "/api/tailnet/mobile/qr"),
        ("POST", "/api/instances/{id}/connect"),
        ("POST", "/api/instances/{id}/refresh-token"),
        ("POST", "/api/instances/{id}/embed-token"),
        # Connection token mint: both the POST that mints and the GET that returns
        # the minted token's state, plus the pre-mint.
        ("POST", "/api/connections/mint"),
        ("GET", "/api/connections/mint"),
        ("POST", "/api/connections/premint"),
        # OAuth client registration (returns/holds a client secret).
        ("PUT", "/api/connections/oauth-clients/{slug}"),
        ("DELETE", "/api/connections/oauth-clients/{slug}"),
        # OAuth grant relays.
        ("POST", "/api/mcp/oauth/relay"),
        ("POST", "/api/wakatime/oauth/authorize"),
        # Secret store: list/usage RETURN secret metadata and values, POST CREATES
        # one, DELETE manages them. The whole surface is owner-only.
        ("GET", "/api/secrets"),
        ("GET", "/api/secrets/usage"),
        ("POST", "/api/secrets"),
        ("DELETE", "/api/secrets/{name}"),
        # Webhook bearer + signing secret.
        ("POST", "/api/webhooks/tokens"),
        ("PATCH", "/api/webhooks/tokens/{token_id}"),
        ("DELETE", "/api/webhooks/tokens/{token_id}"),
        # Shared-crew SSM / Tailscale invites and credentials.
        ("POST", "/api/shared-crew/ssm/invites"),
        ("DELETE", "/api/shared-crew/ssm/invites/{invite_id}"),
        ("POST", "/api/shared-crew/tailscale/credential"),
        ("DELETE", "/api/shared-crew/tailscale/credential"),
        ("POST", "/api/shared-crew/tailscale/invites"),
        ("DELETE", "/api/shared-crew/tailscale/invites/{invite_id}"),
        # Channel login/pairing QR mints (the QR IS the credential to pair a
        # device). The qr/status GET only polls and carries no secret, so it stays
        # in ALLOW.
        ("POST", "/api/channels/weixin/qr/start"),
        ("POST", "/api/channels/whatsapp/qr/start"),
        # KAS sign-in: begin a device or loopback flow and poll it. The poll
        # PERSISTS the chosen account credential in the remote's vault, replacing
        # the remote identity with a credential that outlives the pane. (The
        # ``cancel`` / ``logout`` actions and the ``GET`` status reads carry no
        # mint and stay in ALLOW.)
        ("POST", "/api/kas-login/device"),
        ("POST", "/api/kas-login/loopback"),
        ("POST", "/api/kas-login/poll"),
        # Defense in depth for the routes that return or establish a credential
        # the remote otherwise gates on ``is_direct_local_request`` (the relay now
        # marks its upstream request RELAYED so that gate fails closed, but these
        # are denied here too so a single missed marker cannot expose them):
        #  - the channel QR STATUS returns the live pairing credential while a
        #    device pairs (the qr/start POST is already denied above);
        #  - Slack shared-access reads the owner grant and ADDS / ENABLES members,
        #    i.e. persists owner-equivalent access that outlives the pane.
        ("GET", "/api/channels/weixin/qr/status"),
        ("GET", "/api/channels/whatsapp/qr/status"),
        ("GET", "/api/slack/shared-access"),
        ("PUT", "/api/slack/shared-access"),
        ("POST", "/api/slack/shared-access/users"),
        ("DELETE", "/api/slack/shared-access/users/{user_id}"),
    }
)


#: The full ALLOW set: the shell/asset/WebSocket surface plus the ``/api`` and
#: WebSocket routes the dashboard SPA actually calls, DERIVED by matching the SPA's
#: own call sites against the live route table (``instance_pane_allow_data``,
#: generated; see ``test_pane_route_class.py``). The credential routes are
#: SUBTRACTED here so a route the SPA happens to call can never be relayable merely
#: because it is in the generated set -- ``_DENY_CREDENTIAL`` wins, and the two sets
#: are provably disjoint. Everything not in either set is deny-other (default DENY).
_ALLOW: frozenset[tuple[str, str]] = (_ALLOW_SHELL | PANE_ALLOW_ROUTES) - _DENY_CREDENTIAL


def _canonical_path(resource: Any) -> str | None:
    info = resource.get_info()
    return info.get("path") or info.get("formatter") or None


def _resource_matches(resource: Any, concrete_path: str) -> bool:
    """Whether *resource* serves *concrete_path*, using the RESOURCE'S OWN
    compiled pattern (``aiohttp``'s ``_match``), never a pattern this module
    rebuilds from the canonical string.

    Rebuilding the pattern was a defect class: a canonical with a braced regex
    quantifier (``{id:\\d{1,8}}``) does not split cleanly on ``{...}`` tokens, so a
    hand-rolled matcher mis-parsed it and could fall through to a broader ALLOW.
    aiohttp compiled the authoritative pattern when the route was registered; we
    ask it directly. A plain (static) resource has no token, so an exact-string
    compare is enough and is the cheap path.
    """
    match = getattr(resource, "_match", None)
    if callable(match):
        return match(concrete_path) is not None
    # No private matcher (a resource shape without one): fall back to exact equality
    # on the canonical. Never a reconstructed regex -- a path that does not match
    # exactly is simply not served by this resource, the safe (deny) direction.
    canonical = _canonical_path(resource)
    return canonical is not None and canonical == concrete_path


def _resolve(router: Any, method: str, concrete_path: str) -> tuple[str, str] | None:
    """The ``(METHOD, canonical)`` of the registered route that serves
    ``method concrete_path``, or ``None`` if the router serves no such route.

    Iterates the resources the same way the route census does. A static prefix
    mount carries no path/formatter and is skipped, so a bundled-asset mount is not
    treated as a route here (the pane's assets are the hashed ``/assets`` route).
    The match itself is aiohttp's own, so a braced regex quantifier in a canonical
    is read by the engine that compiled it.
    """
    for resource in router.resources():
        canonical = _canonical_path(resource)
        if not canonical or not _resource_matches(resource, concrete_path):
            continue
        for route in resource:
            if route.method in ("HEAD", "OPTIONS"):
                continue
            if route.method == method or route.method == "*":
                return (route.method, canonical)
        # The path matched but not the method: keep looking for another resource.
    return None


def classify(router: Any, method: str, concrete_path: str) -> PaneRouteClass:
    """The class of the route ``method concrete_path`` resolves to on *router*.

    Default DENY: a path that resolves to no registered route, or to one in neither
    ALLOW nor DENY_CREDENTIAL, is ``DENY_OTHER``.

    A ``HEAD`` is classified as the ``GET`` it mirrors: aiohttp auto-serves HEAD
    from a GET route and never registers HEAD separately, so a HEAD asset probe
    would otherwise resolve to nothing and be denied. Normalizing here keeps the
    allowlist keyed on GET alone.
    """
    lookup_method = "GET" if method == "HEAD" else method
    resolved = _resolve(router, lookup_method, concrete_path)
    if resolved is None:
        return PaneRouteClass.DENY_OTHER
    route_method, canonical = resolved
    # ``route_method`` is the registered method (or ``*``); ``lookup_method`` is the
    # request's, HEAD folded to GET. Both are checked so a ``*`` route and a
    # concretely-registered one classify the same.
    if (route_method, canonical) in _DENY_CREDENTIAL or (
        lookup_method,
        canonical,
    ) in _DENY_CREDENTIAL:
        return PaneRouteClass.DENY_CREDENTIAL
    if (route_method, canonical) in _ALLOW or (lookup_method, canonical) in _ALLOW:
        return PaneRouteClass.ALLOW
    return PaneRouteClass.DENY_OTHER
