"""The HTTP relay route that trades a pane capability for one forward.

Second slice of Phase 1a (RFC ``docs/request-for-change/rfc-remote-crew-pane-relay.md``),
paired with the capability store and mint route in
:mod:`kiro_crew.dashboard.instance_pane_relay`. A request under
``/instance-pane/<capability>/...`` carries no hub credential -- the capability
in the path is its only proof. This route validates the capability, then
forwards the request over the instance's already-open forward, with the hub as
the client of its own loopback (the manager-held credential is the cookie jar;
the browser's own cookies, ``Authorization`` and forwarded-peer headers never
cross). The response is stripped to an allowlist so the remote cannot write the
hub's cookies or storage or lower its CSP, and every relay response carries the
pane CSP, which keeps the pane in an opaque origin.

The whole route is dark until the owner turns ``instances.pane_relay`` on: while
off the route answers ``404`` and the mint route refuses, so no capability
exists to reach it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any
from urllib.parse import unquote

from aiohttp import WSMsgType, web

from kiro_crew.config import KiroCrewConfig
from kiro_crew.dashboard.handlers_instances_gate import _audit
from kiro_crew.dashboard.instance_pane_relay import PaneCapability, _mint_peer_key, get_store
from kiro_crew.dashboard.instance_pane_route_class import PaneRouteClass, classify
from kiro_crew.dashboard.instance_pane_shell_rewrite import rewrite_pane_shell
from kiro_crew.instances.ssh_tunnel_manager import TunnelState
from kiro_crew.instances.ssh_tunnel_manager_peer import ProxyRequestError

logger = logging.getLogger(__name__)

#: The capability prefix every relay URL sits under. The trailing slash matches
#: the exact-prefix auth exemption in ``token_auth_paths._BYPASS_PREFIXES``.
PANE_RELAY_PREFIX = "/instance-pane/"

#: The separator in a URL path -- ``/`` on every platform (RFC 3986), NOT the
#: filesystem separator. Named (as in ``handlers_instances_peer``) so splitting a
#: URL path reads as a URL operation, not a path-join that ``os.path.join`` /
#: ``pathlib`` would handle: on Windows those emit ``\``, which is not a URL
#: separator and would corrupt the forwarded path.
_URL_PATH_SEP = "/"

#: Methods the relay forwards. The pane is a dashboard SPA, so it needs the full
#: read/write set a browser issues; a capability request reaches only one
#: instance's forward, never the hub's own routes.
_RELAY_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})

#: Methods for which a browser legitimately omits the ``Origin`` header (safe,
#: non-state-changing). Any OTHER method arriving with no ``Origin`` is refused:
#: the pane's own fetch always sends ``Origin: null`` on an unsafe method, so an
#: absent one is a forged cross-site request, not a same-origin one.
_CSRF_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

#: The largest HTML body the relay will BUFFER to rewrite as the shell. A real
#: dashboard shell is tens of KB; a larger text/html body is not a shell this
#: relay rewrites, and buffering it unbounded would let a remote grow hub memory
#: or stall the event loop. Past this the body streams through unrewritten.
#: shortcut: 2 MiB is ~40x the current shell; raise it only if the built shell
#: ever approaches it (the shell-rewrite test reads the real built shell).
_SHELL_MAX_BYTES = 2 * 1024 * 1024

#: Per-frame size cap and idle timeout for a relayed pane WebSocket. The browser
#: side uses the same frame cap the upstream dial does (``ssh_tunnel_manager_peer``
#: ``_WS_MAX_MSG_BYTES``), and the pump closes the pair after this idle period with
#: no frame either way, so a silent socket cannot be held open forever.
_WS_MAX_MSG_BYTES = 4 * 1024 * 1024
_WS_IDLE_TIMEOUT_SECS = 300.0


def _is_shell_path(forward_path: str) -> bool:
    """True if *forward_path* (the tail with no leading slash, percent-encoded) is
    the SPA shell document rather than an asset or API path. The shell is served
    at ``/`` and at the SPA's client-side router paths, which resolve through the
    catch-all name route -- i.e. a single path segment with no dot (no file
    extension) and not under ``api/``, ``assets/`` or another asset mount. Only a
    GET of such a path is rewritten; everything else streams unchanged."""
    path = unquote(forward_path).split("?", 1)[0].split("#", 1)[0].strip("/")
    if path == "":
        return True  # the root shell
    # An asset or API path is never the shell.
    for prefix in ("api/", "assets/", "sprites/", "fonts/", "vendor/", "app-assets/"):
        if path.startswith(prefix):
            return False
    # The SPA shell and its client-side routes are single, extension-less segments
    # (e.g. `chat`, `settings`). A dotted last segment is a file (an asset), and a
    # multi-segment path is not the catch-all name route.
    if "/" in path:
        return False
    return "." not in path


#: A pane capability is a 15-minute bearer bound to one forward, peer and
#: generation. The hub forwards each request on the manager-held REMOTE session,
# The relay forwards NO browser request header to the remote: ``proxy_request``
# is handed only the method, path, query, body and Content-Type, and it builds
# the remote request's headers itself (the manager-held credential as the
# port-scoped cookie). So the browser's ``Cookie``, ``Authorization``,
# ``X-Internal-Secret``, ``Forwarded`` and every ``X-Forwarded-*`` / ``X-Real-IP``
# / ``Tailscale-*`` the remote's own forwarded-peer reading would trust cannot
# cross -- structurally, not by an allowlist this layer would have to maintain.
# The one header value that must travel, ``Content-Type``, is passed explicitly.

#: Response headers forwarded from the remote to the browser -- an explicit
#: ALLOWLIST. Everything else is dropped. Named drops that would otherwise harm
#: the hub origin: ``Set-Cookie`` (cookies are keyed by host, not port or path,
#: so a relayed ``Set-Cookie`` could overwrite the hub's own ``mc_token_<port>``);
#: ``Clear-Site-Data`` (would wipe the hub origin's storage); the remote's own
#: ``Content-Security-Policy`` (the relay sends the pane CSP instead); ``Refresh``,
#: ``Link`` and ``Service-Worker-Allowed``.
#: ``content-encoding`` and ``content-length`` are deliberately NOT here:
#: ``proxy_request`` reads the forward through an aiohttp ``ClientSession`` that
#: transparently DECOMPRESSES the body, so the bytes streamed on are already
#: decoded. Forwarding the remote's ``Content-Encoding`` (and its compressed
#: ``Content-Length``) would label decoded bytes as still-compressed and the
#: browser would fail to decode them. aiohttp sets the correct framing on the
#: streamed response itself.
_RELAY_RESP_ALLOW_HEADERS = frozenset(
    {
        "content-type",
        "content-disposition",
        "etag",
        "last-modified",
        "accept-ranges",
        "content-range",
        "vary",
    }
)
# The capability is a bearer secret in the URL path, so no relay response may be
# cached: a shared or intermediary cache keyed on that URL would serve one pane's
# bytes to the next holder of the path. ``cache-control`` and ``expires`` are
# therefore NOT forwarded (dropped from the allowlist above) and every relay
# response is stamped ``no-store`` in ``_relay_response``.

# The capability is a bearer secret in a URL path (``/instance-pane/<cap>/...``).
# It is masked for every log handler by the record-factory floor in
# ``log_redaction.py`` (installed at gateway boot, covering ``aiohttp.access`` and
# every other logger), so this module logs the request target plainly and the floor
# does the masking -- one choke point, not one per sink.


def pane_csp(prefix_origin: str) -> str:
    """The Content-Security-Policy every relay response carries (RFC §5).

    ``_BASE_CSP`` with these changes, so the real SPA keeps everything it uses
    today: a ``sandbox`` directive with no ``allow-same-origin`` (the pane is an
    opaque origin even opened at top level); ``connect-src`` and ``form-action``
    scoped to the capability prefix (and its ``wss:`` twin); and NO
    ``frame-ancestors`` directive.

    No ``frame-ancestors``: the server cannot reliably tell the outer pane
    document from a frame the pane itself nests (both are fetched as an iframe,
    §6 item 6 marks this "to verify in a browser"), and no source expression
    matches an opaque middle ancestor anyway, so a ``'self'`` on a nested
    response would wrongly REFUSE a legitimate nested frame. Omitting it is the
    safe choice: a relay URL is on the hub's own origin, which only the hub's own
    ``frame-src 'self'`` admits, and the ``sandbox`` directive (no
    ``allow-same-origin``) keeps the document opaque even if another context
    loads it, so there is nothing for ``frame-ancestors`` to add here. The
    iframe mount also carries the ``sandbox`` attribute (a later phase)."""
    # Imported lazily: server.py imports many dashboard modules, so importing it
    # at module top would risk a cycle. _BASE_CSP is a format template.
    from kiro_crew.dashboard.server import _BASE_CSP

    # The WebSocket twin of the prefix origin: `wss://` for an https hub, `ws://`
    # for an http one. Using `wss://` unconditionally would block the pane's own
    # WebSocket on an http hub (connect-src would not match `ws://...`).
    scheme = prefix_origin.split("://", 1)[0].lower()
    ws_scheme = "ws://" if scheme == "http" else "wss://"
    ws_origin = ws_scheme + prefix_origin.split("://", 1)[-1]
    scoped = f"{prefix_origin} {ws_origin}"
    base = _BASE_CSP.format(
        connect_src_extra="",
        frame_src_extra="",
        # A placeholder the loop drops: the relay sends no frame-ancestors.
        frame_ancestors="'self'",
    )
    # Scope connect-src and form-action to the pane's own prefix, in place of the
    # hub's own sources; drop frame-ancestors entirely.
    directives = []
    for directive in base.split("; "):
        name = directive.split(" ", 1)[0]
        if name == "connect-src":
            directives.append(f"connect-src {scoped}")
        elif name == "form-action":
            directives.append(f"form-action {scoped}")
        elif name == "frame-ancestors":
            continue
        else:
            directives.append(directive)
    policy = "; ".join(d for d in directives if d)
    # The sandbox directive makes the document opaque even at top level, with no
    # allow-same-origin.
    return "sandbox allow-scripts allow-forms allow-popups allow-modals allow-downloads; " + policy


def _raw_capability_and_tail(request: web.Request) -> tuple[str, str]:
    """``(capability, raw_tail)`` read from the ENCODED path, not the decoded
    match_info -- aiohttp percent-decodes a dynamic capture, so ``a%2fb`` would
    reach ``match_info`` already split into ``a/b`` and an encoded-separator
    check on it would never fire. ``raw_path`` keeps the bytes as sent."""
    raw = request.raw_path.split("?", 1)[0]
    # Strip the exact prefix; anything not under it is not ours (empty tail).
    if not raw.startswith(PANE_RELAY_PREFIX):
        return "", ""
    rest = raw[len(PANE_RELAY_PREFIX) :]
    capability, _, raw_tail = rest.partition("/")
    return capability, raw_tail


def _decode_tail(raw_tail: str) -> str | None:
    """The forwarded path, or ``None`` if it escapes the prefix. Checks the RAW
    (still-encoded) tail so an encoded separator or dot cannot slip past: a
    ``%2e`` / ``%2f`` in any case, or a ``..`` / ``.`` segment, is refused.

    Returns the tail STILL PERCENT-ENCODED. ``proxy_request`` -> ``_peer_target``
    pastes the path straight into ``http://127.0.0.1:<port>/<path>`` with no
    re-encoding, so forwarding the decoded form would let a ``%23`` (``#``) or
    ``%3F`` (``?``) in a path SEGMENT read as a URL fragment or query on the
    remote -- hitting a different resource than the SPA named with
    ``encodeURIComponent``. Keeping it encoded preserves the exact path."""
    lowered = raw_tail.lower()
    if "%2e" in lowered or "%2f" in lowered or "%5c" in lowered:
        return None
    for segment in raw_tail.split(_URL_PATH_SEP):
        if segment in ("..", "."):
            return None
    return raw_tail


def _pane_route_class(router: Any, method: str, forward_path: str) -> PaneRouteClass:
    """Classify the route ``method /<forward_path>`` resolves to on the remote.

    *forward_path* is the tail with no leading slash, still percent-encoded (see
    :func:`_decode_tail`). It is decoded here so the router's own matching sees the
    real path -- ``_decode_tail`` has already refused ``%2e``/``%2f``/``%5c`` and dot
    segments, so decoding only normalizes an escaped letter back to itself.

    The hub and the remote run the same ``kiro_crew`` code, so the hub's own router
    (``router``) is the authority for what routes the remote serves and what shape
    each has. :func:`classify` returns ALLOW only for the pane surface the
    classification table names; a credential-minting route is DENY_CREDENTIAL and
    anything else -- including a route no one classified -- is DENY_OTHER. Default
    DENY: only ALLOW is forwarded.
    """
    decoded = unquote(forward_path)
    return classify(router, method, "/" + decoded)


async def _valid_capability(
    request: web.Request, capability: str
) -> tuple[PaneCapability | None, str]:
    """The live, peer-matching, current-forward entry for *capability*, or
    ``(None, reason)``.

    Every failure answers the SAME plain 404 at the route; the reason is for the
    (redacted) log only, never the response body or a different status, so the
    outcome is no oracle for which check failed. Fail-closed throughout: a peer
    that cannot be resolved, or a forward that moved, is a refusal."""
    store = get_store(request.app)
    entry = store.lookup(capability)
    if entry is None:
        return None, "unknown or expired"
    # Peer pin: the capability is bound to the peer that minted it, resolved the
    # SAME way the mint resolved it (tailnet identity when present, else the
    # entry/loopback or ip fallback). A mismatch, or a peer that cannot be read,
    # is refused -- fail-closed, so a leaked capability does not work from
    # elsewhere and an unresolved peer is not a free pass.
    peer = await _mint_peer_key(request)
    if peer != entry.peer:
        return None, "peer mismatch"
    # Forward generation + port: a capability is bound to the forward that was up
    # when it was minted. If the forward was torn down and rebuilt (a new
    # connected_at / local_port), or the instance was removed and recreated, the
    # old capability must NOT reach the new forward. The live forward must match
    # the binding exactly; anything else (including a disconnected forward) is the
    # same plain 404, never a 503 that would reveal the forward's state.
    mgr = getattr(request.app["state"], "instances_manager", None)
    if mgr is None:
        return None, "manager unavailable"
    status = mgr.status(entry.instance_id)
    # The forward must be CONNECTED, not merely holding a port: teardown sets the
    # state to STOPPED while keeping local_port/connected_at, and a capability that
    # validated on a retained port would then get a 503 from proxy_request -- a
    # state oracle. Any non-CONNECTED state is the same plain 404.
    if (
        status is None
        or status.state is not TunnelState.CONNECTED
        or not getattr(status, "local_port", 0)
    ):
        return None, "forward down"
    if status.local_port != entry.forward_port or status.connected_at != entry.forward_generation:
        return None, "forward moved"
    return entry, ""


async def api_instance_pane_relay(request: web.Request) -> web.StreamResponse:
    """ANY /instance-pane/{capability}/{path:.*} -- relay to one forward.

    Dark unless ``instances.pane_relay`` is on: while off the route answers 404,
    the same answer an unknown capability gets, so toggling the setting is not an
    oracle either. A valid capability relays the request over its instance's
    forward; an unknown, expired, revoked, other-instance or other-peer
    capability gets a plain 404.
    """
    cfg = KiroCrewConfig.load()
    # Read the capability and tail from the ENCODED path: aiohttp decodes
    # match_info, so a traversal check must see the raw bytes (finding below).
    capability, raw_tail = _raw_capability_and_tail(request)

    if not cfg.instances.pane_relay:
        # Off: nothing is minted and nothing relays. 404, not 403, so the setting
        # state is not observable from the relay path.
        return web.Response(status=404)

    entry, reason = await _valid_capability(request, capability)
    if entry is None:
        # A refused relay is a security event: a capability was presented and did
        # not validate. The reason is recorded; the capability never is.
        logger.debug("pane relay: capability refused (%s)", reason)
        _audit("pane_relay_serve", "denied", error=reason)
        return web.Response(status=404)

    method = request.method.upper()
    if method not in _RELAY_METHODS:
        _audit("pane_relay_serve", "denied", request_id=entry.instance_id, error="method")
        return web.Response(status=405)
    if method == "OPTIONS":
        # The pane's own CORS preflight is answered by the relay, not forwarded.
        return _preflight_response(request, capability)

    # Traversal check on the RAW tail, then decode the clean path to forward. An
    # encoded separator or dot segment (``%2f`` / ``%2e`` / ``..``) is refused
    # before anything is forwarded.
    forward_path = _decode_tail(raw_tail)
    if forward_path is None:
        _audit("pane_relay_serve", "denied", request_id=entry.instance_id, error="path traversal")
        return web.Response(status=400)

    # A pane may reach the SPA shell, its assets, its read/stream API and the
    # WebSocket -- but NOT a route that mints a credential outliving the capability
    # (login link, QR, a token for this or another hub, a new remote session). A
    # refused route is the SAME plain 404 as any other refusal, so the status is no
    # oracle for which check failed.
    route_class = _pane_route_class(request.app.router, method, forward_path)
    if route_class is not PaneRouteClass.ALLOW:
        # Default DENY: only a route the classification table marks ALLOW is
        # forwarded. A credential-minting route is named so the audit says why; any
        # other route, classified deny-other or not classified at all, is the same
        # plain 404 so the status is no oracle for which.
        reason = (
            "credential route"
            if route_class is PaneRouteClass.DENY_CREDENTIAL
            else "route not allowed"
        )
        _audit("pane_relay_serve", "denied", request_id=entry.instance_id, error=reason)
        return web.Response(status=404)

    # Origin check, fail-CLOSED on a state-changing method. The pane is an opaque
    # origin, so its own requests carry `Origin: null`; the hub presents the
    # forward's own origin in its place. A real cross-site Origin is always
    # refused. The subtlety is the ABSENT Origin: a browser omits it on a
    # top-level navigation and on some same-origin GETs, but a POST/PUT/PATCH/
    # DELETE issued by the pane's own fetch always sends one (`null` here), so an
    # unsafe method with NO Origin is a forged cross-site request and is refused.
    # Only safe methods (GET/HEAD) may arrive without an Origin.
    browser_origin = request.headers.get("Origin")
    if browser_origin is not None and browser_origin != "null":
        # A real cross-site Origin on a capability request: refused, and the
        # permission decision is recorded (the capability itself never is).
        _audit("pane_relay_serve", "denied", request_id=entry.instance_id, error="origin refused")
        return web.Response(status=403)
    if browser_origin is None and method not in _CSRF_SAFE_METHODS:
        # A state-changing method with no Origin header: refused rather than
        # trusted. Failing closed here is what keeps the Origin check from being a
        # no-op a cross-site form could skip past.
        _audit("pane_relay_serve", "denied", request_id=entry.instance_id, error="origin absent")
        return web.Response(status=403)

    mgr = getattr(request.app["state"], "instances_manager", None)
    if mgr is None:
        return web.Response(status=502)

    # A WebSocket upgrade (the pane's live events, STT, terminal) is relayed by a
    # dedicated bidirectional pump, not the HTTP proxy -- the capability, route
    # class and Origin have all been checked above exactly as for an HTTP request.
    if _is_websocket_upgrade(request):
        return await _relay_websocket(
            request, mgr, entry.instance_id, forward_path, capability, list(request.query.items())
        )

    body = await request.read() if request.body_exists else None
    # Preserve REPEATED query keys (?kind=a&kind=b): a dict would collapse them
    # and a remote getall() reader would see only one. A list of pairs keeps them.
    params = list(request.query.items())
    # Forward the browser's Range so the remote serves a 206 for media, not the
    # whole file as 200. proxy_request only admits range/if-range/forwarded from
    # here; no browser credential or forwarded-peer header can ride along.
    extra_headers = _relay_forwarded_header()
    for _h in ("Range", "If-Range"):
        _v = request.headers.get(_h)
        if _v is not None:
            extra_headers[_h] = _v

    # Re-validate AFTER reading the body: a body read can await, and the forward
    # could be torn down and rebuilt during it. Revalidating immediately before
    # proxy_request closes the window where a stale capability's binding would
    # otherwise authorize a request against a replacement forward.
    entry, reason = await _valid_capability(request, capability)
    if entry is None:
        logger.debug("pane relay: capability refused after body read (%s)", reason)
        _audit("pane_relay_serve", "denied", error=reason)
        return web.Response(status=404)

    try:
        async with mgr.proxy_request(
            entry.instance_id,
            method,
            forward_path,
            params=params,
            data=body,
            content_type=request.headers.get("Content-Type", ""),
            extra_request_headers=extra_headers,
            # A remote 401/403 is the remote's own reply to the pane (a feature
            # off, a session gone), not this hub's credential failing: forward it
            # through rather than re-mint over SSH and mask it as a 502.
            remint_on_auth_failure=False,
        ) as upstream:
            # Record the capability-admission decision: a valid capability was
            # accepted and relayed to this instance. The capability is never in
            # the record (only the instance id).
            _audit("pane_relay_serve", "success", request_id=entry.instance_id)
            return await _relay_response(request, upstream, capability, forward_path)
    except ProxyRequestError as e:
        # The capability only appears here in the forward URL's path form, which the
        # log_redaction record factory masks on the rendered record.
        logger.debug("pane relay: forward failed (%s)", e)
        return web.Response(status=getattr(e, "http_status", 502) or 502)


def _pane_prefix(capability: str) -> str:
    """``/instance-pane/<capability>/`` -- the path prefix a pane's refs sit under
    (no scheme or host; that is ``_prefix_origin``)."""
    return f"{PANE_RELAY_PREFIX}{capability}/"


def _prefix_origin(request: web.Request, capability: str) -> str:
    """``https://<hub host>/instance-pane/<capability>/`` for this request. Used
    only to scope the pane CSP's connect-src/form-action, never as response
    content, so it is not an HTML/template sink."""
    scheme = request.headers.get("X-Forwarded-Proto", request.scheme)
    host = request.host
    # Not a Flask response body: this string is only used as a CSP source
    # (connect-src/form-action scope), never returned to a browser as content.
    return f"{scheme}://{host}{PANE_RELAY_PREFIX}{capability}/"  # nosemgrep: python.flask.security.audit.directly-returned-format-string.directly-returned-format-string


def _preflight_response(request: web.Request, capability: str) -> web.Response:
    """Answer the pane's own CORS preflight locally (never forwarded)."""
    resp = web.Response(status=204)
    _apply_relay_headers(resp, request, capability)
    resp.headers["Access-Control-Allow-Methods"] = "GET, HEAD, POST, PUT, PATCH, DELETE"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Range"
    return resp


def _apply_relay_headers(resp: web.StreamResponse, request: web.Request, capability: str) -> None:
    """Attach the headers every relay response carries, independent of the
    remote's own (which are dropped). The pane CSP carries no frame-ancestors
    (see pane_csp); the opaque sandbox is what protects the relay URL."""
    resp.headers["Content-Security-Policy"] = pane_csp(_prefix_origin(request, capability))
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    # The pane is an opaque origin: its own module scripts, fonts and fetches are
    # cross-origin requests with Origin: null. The relay answers them openly and
    # WITHOUT credentials, which is safe because the response carries no hub
    # credential and reaching it took the capability in the path.
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"


def _rewrite_location(location: str, request: web.Request, capability: str) -> str | None:
    """A redirect the relay rewrites into the prefix, or ``None`` to refuse it as
    a 502. The relay never follows a redirect (SSRF guard in ``proxy_request``)
    and never lets one leave the prefix.

    Only a root-relative path with NO dot segment or encoded separator is
    rewritten: a ``..`` (or ``%2e`` / ``%2f`` / ``%5c``) in the remote's
    ``Location`` could otherwise climb out of the capability prefix once the
    browser resolves the rewritten URL. Anything absolute, or carrying such a
    segment, is refused."""
    # URL control characters (tab, newline, CR) are STRIPPED by the browser's URL
    # parser before it resolves the path, so `/.\t./api` would become `/../api`
    # AFTER this check and climb out of the prefix. Refuse any Location carrying
    # one, before the dot-segment check.
    if any(ch in location for ch in ("\t", "\n", "\r", "\x00")):
        return None
    if not location.startswith("/") or location.startswith("//"):
        # Absolute, scheme-relative, or not root-relative: refused.
        return None
    lowered = location.lower()
    if "%2e" in lowered or "%2f" in lowered or "%5c" in lowered or "\\" in location:
        return None
    tail = location.lstrip("/")
    for segment in tail.split(_URL_PATH_SEP):
        if segment in ("..", "."):
            return None
    return f"{PANE_RELAY_PREFIX}{capability}/{tail}"


def _relay_forwarded_header() -> dict[str, str]:
    """The ``Forwarded`` header the relay attaches to every upstream request, so
    the REMOTE's ``is_direct_local_request`` fails closed.

    The relay reaches the remote over a loopback forward and sends no browser
    headers, which would otherwise look to the remote exactly like a DIRECT LOCAL
    OWNER request (loopback peer + no forwarding header) -- unlocking the remote's
    secret-reveal / config-write gates and its ``is_direct_local_request``-guarded
    routes (a WhatsApp pairing credential, Slack shared-access). A relayed pane is
    none of those: it is a bearer-capability request arriving through the product's
    remote path. Marking it ``Forwarded`` (RFC 7239) makes the remote treat it as
    remote, which is the honest and fail-closed answer. The value names no real
    client (``for=unknown``): its PRESENCE is the whole signal the gate reads."""
    return {"Forwarded": "for=unknown"}


def _is_websocket_upgrade(request: web.Request) -> bool:
    """A WebSocket handshake: ``Upgrade: websocket`` with ``Connection: upgrade``.
    Both headers are matched case-insensitively and the Connection header is a
    comma list, so ``keep-alive, Upgrade`` counts."""
    upgrade = request.headers.get("Upgrade", "").strip().lower()
    if upgrade != "websocket":
        return False
    connection = request.headers.get("Connection", "").lower()
    return "upgrade" in (token.strip() for token in connection.split(","))


async def _relay_websocket(
    request: web.Request,
    mgr: Any,
    instance_id: str,
    forward_path: str,
    capability: str,
    params: list,
) -> web.StreamResponse:
    """Relay a browser WebSocket to the remote over the forward, pumping frames
    both ways until either side closes.

    The requested subprotocols are carried to the remote so it can select one,
    and the selected protocol is echoed back to the browser. Text, binary and
    close frames (with their code) cross in both directions; aiohttp answers
    ping/pong itself (``autoping``). Each frame is size-capped by the upstream
    dial, and an idle period with no frame either way closes the socket, so a
    silent remote cannot pin the connection open forever. The capability appears
    only in the forward path form, which the log-redaction floor masks."""
    # Open the upstream FIRST, so a remote that refuses the handshake becomes a
    # plain failed response rather than a browser socket accepted then dropped.
    protocols = tuple(
        p.strip() for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",") if p.strip()
    )
    try:
        async with mgr.proxy_websocket(
            instance_id, forward_path, protocols=protocols, params=params
        ) as upstream:
            # aiohttp selects and echoes the subprotocol from `protocols` on the
            # browser socket; the remote already saw the same offered list.
            browser_ws = web.WebSocketResponse(
                protocols=protocols or (),
                max_msg_size=_WS_MAX_MSG_BYTES,
            )
            await browser_ws.prepare(request)
            _audit("pane_relay_ws", "success", request_id=instance_id)
            await _pump_websocket(browser_ws, upstream)
            return browser_ws
    except ProxyRequestError as e:
        logger.debug("pane relay: websocket forward failed (%s)", e)
        # The handshake never completed, so a plain HTTP error is the right answer.
        return web.Response(status=getattr(e, "http_status", 502) or 502)


async def _pump_websocket(browser_ws: Any, upstream: Any) -> None:
    """Copy frames between the browser and the upstream socket until one closes.

    Two tasks, one per direction; each records activity on every forwarded frame.
    A watchdog closes the pair only after a full IDLE interval with NO frame in
    EITHER direction -- the deadline is reset per frame, so an actively used socket
    (a live terminal, a steady event stream) is never cut at a fixed lifetime,
    while a genuinely silent socket is still bounded. When either direction ends (a
    close frame or an error) or the idle watchdog fires, all tasks are cancelled
    and the browser socket is closed, carrying the remote's close code when any."""
    loop = asyncio.get_event_loop()
    last_activity = loop.time()

    def _touch() -> None:
        nonlocal last_activity
        last_activity = loop.time()

    async def _browser_to_remote() -> None:
        async for msg in browser_ws:
            _touch()
            if msg.type == WSMsgType.TEXT:
                await upstream.send_str(msg.data)
            elif msg.type == WSMsgType.BINARY:
                await upstream.send_bytes(msg.data)
            else:  # CLOSE / CLOSING / CLOSED / ERROR
                break

    async def _remote_to_browser() -> None:
        async for msg in upstream:
            _touch()
            if msg.type == WSMsgType.TEXT:
                await browser_ws.send_str(msg.data)
            elif msg.type == WSMsgType.BINARY:
                await browser_ws.send_bytes(msg.data)
            else:  # CLOSE / CLOSING / CLOSED / ERROR
                break

    async def _idle_watchdog() -> None:
        # Sleep until the idle deadline; if a frame arrived meanwhile, the deadline
        # moved forward, so sleep again for the remainder. Returns (ending the
        # pump) only after a full idle interval with no traffic either way.
        while True:
            remaining = (last_activity + _WS_IDLE_TIMEOUT_SECS) - loop.time()
            if remaining <= 0:
                return
            await asyncio.sleep(remaining)

    pump = [
        asyncio.ensure_future(_browser_to_remote()),
        asyncio.ensure_future(_remote_to_browser()),
        asyncio.ensure_future(_idle_watchdog()),
    ]
    try:
        await asyncio.wait(pump, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in pump:
            if not task.done():
                task.cancel()
        # Propagate a clean close: carry the upstream's close code to the browser
        # when the remote closed, else close both plainly.
        close_code = getattr(upstream, "close_code", None)
        with contextlib.suppress(Exception):
            if close_code is not None:
                await browser_ws.close(code=close_code)
            else:
                await browser_ws.close()


async def _relay_response(
    request: web.Request,
    upstream: object,
    capability: str,
    forward_path: str,
) -> web.StreamResponse:
    """Build the browser response from the remote's, stripped to the allowlist
    and carrying the pane CSP. Streamed so a large asset or a long body is pumped
    rather than buffered."""
    status = getattr(upstream, "status", 502)
    up_headers = getattr(upstream, "headers", {})

    # A redirect is rewritten into the prefix or refused; it is never followed.
    if status in (301, 302, 303, 307, 308):
        location = up_headers.get("Location", "")
        rewritten = _rewrite_location(location, request, capability) if location else None
        if rewritten is None:
            return web.Response(status=502)
        redirect = web.Response(status=status)
        redirect.headers["Location"] = rewritten
        _apply_relay_headers(redirect, request, capability)
        redirect.headers["Cache-Control"] = "no-store"
        return redirect

    ct = (up_headers.get("Content-Type") or "").split(";")[0].strip().lower()

    # The HTML shell is the one response that must be rewritten rather than
    # streamed: the remote built it with a root base, so its bootstrap refs
    # (/assets, /vendor, the icons) point at the hub root and escape the pane
    # prefix. Rewrite ONLY the real shell -- a GET of the SPA document that
    # answered 200 with text/html -- never an arbitrary text/html body. A POST
    # response, a non-200, or an API/asset that happens to be text/html streams
    # through unchanged, so a crafted body can neither be rewritten nor force the
    # buffering path. The shell is a few KB; the buffer is byte-capped below.
    if (
        ct == "text/html"
        and request.method == "GET"
        and status == 200
        and _is_shell_path(forward_path)
    ):
        return await _relay_html_shell(request, upstream, capability, up_headers, status)

    resp = web.StreamResponse(status=status)
    for name, value in up_headers.items():
        if name.lower() in _RELAY_RESP_ALLOW_HEADERS:
            resp.headers[name] = value
    _apply_relay_headers(resp, request, capability)
    # Every relay response is uncacheable: the capability is a bearer secret in
    # the URL path, so a cache keyed on that URL must not retain any pane bytes.
    resp.headers["Cache-Control"] = "no-store"

    await resp.prepare(request)
    body_iter = getattr(upstream, "content", None)
    if body_iter is not None:
        async for chunk in body_iter.iter_chunked(65536):
            await resp.write(chunk)
    await resp.write_eof()
    return resp


async def _relay_html_shell(
    request: web.Request,
    upstream: object,
    capability: str,
    up_headers: object,
    status: int,
) -> web.StreamResponse:
    """Buffer the remote's HTML shell (bounded), rebase its bootstrap refs under
    the pane prefix, and return it as a non-streamed response. Reached only for a
    GET of the shell path that answered 200 text/html, so an asset or API body is
    never rewritten.

    The body is buffered only up to ``_SHELL_MAX_BYTES``. A real dashboard shell
    is tens of KB; anything larger is not a shell this relay should rewrite, and
    buffering it unbounded would let a remote grow hub memory or stall the event
    loop. Past the cap the response is STREAMED through unrewritten (the pane will
    not boot from an oversized shell, but the hub stays bounded) rather than
    buffered."""
    body_iter = getattr(upstream, "content", None)
    chunks: list[bytes] = []
    total = 0
    crossing: bytes | None = None
    if body_iter is not None:
        async for chunk in body_iter.iter_chunked(65536):
            total += len(chunk)
            if total > _SHELL_MAX_BYTES:
                # This chunk crossed the cap and is ALREADY consumed from the
                # iterator; keep it so the oversized stream writes it between the
                # buffered prefix and the iterator remainder rather than dropping
                # it (which would silently corrupt the relayed body).
                crossing = chunk
                break
            chunks.append(chunk)
    if crossing is not None:
        # Too large to be a shell: stream it on unchanged and unbuffered, draining
        # the rest of the body so the forward is not left half-read.
        return await _stream_oversized_shell(
            request, upstream, capability, up_headers, status, chunks, crossing, body_iter
        )
    raw = b"".join(chunks)
    try:
        rewritten = rewrite_pane_shell(raw.decode("utf-8"), _pane_prefix(capability)).encode(
            "utf-8"
        )
    except UnicodeDecodeError:
        # Not decodable as UTF-8 text despite the text/html label: forward the
        # bytes unchanged rather than corrupt them. A real shell is always UTF-8.
        rewritten = raw
    resp = web.Response(status=status, body=rewritten)
    for name, value in dict(up_headers).items():  # type: ignore[call-overload]
        # Content-Length is recomputed by aiohttp from the rewritten body, so the
        # remote's (now stale) length is not forwarded.
        if name.lower() in _RELAY_RESP_ALLOW_HEADERS and name.lower() != "content-length":
            resp.headers[name] = value
    _apply_relay_headers(resp, request, capability)
    resp.headers["Cache-Control"] = "no-store"
    return resp


async def _stream_oversized_shell(
    request: web.Request,
    upstream: object,
    capability: str,
    up_headers: object,
    status: int,
    buffered: list[bytes],
    crossing: bytes,
    body_iter: object,
) -> web.StreamResponse:
    """Stream a text/html body that exceeded the shell byte cap, UNREWRITTEN. The
    already-buffered prefix is written first, THEN the chunk that crossed the cap
    (already consumed from the iterator, so it must be written here or it is lost),
    then the rest of the body is pumped without buffering -- so the relayed bytes
    are exactly the remote's, hub memory stays bounded and the forward is fully
    read."""
    resp = web.StreamResponse(status=status)
    for name, value in dict(up_headers).items():  # type: ignore[call-overload]
        if name.lower() in _RELAY_RESP_ALLOW_HEADERS and name.lower() != "content-length":
            resp.headers[name] = value
    _apply_relay_headers(resp, request, capability)
    resp.headers["Cache-Control"] = "no-store"
    await resp.prepare(request)
    for chunk in buffered:
        await resp.write(chunk)
    await resp.write(crossing)  # the chunk that crossed the cap, not dropped
    if body_iter is not None:
        async for chunk in body_iter.iter_chunked(65536):  # type: ignore[attr-defined]
            await resp.write(chunk)
    await resp.write_eof()
    return resp
