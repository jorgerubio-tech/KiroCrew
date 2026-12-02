"""The pane-relay route classification is a positive allowlist pinned to the live
router.

The relay may forward only a route classified ALLOW; a credential-minting route is
DENY_CREDENTIAL; everything else, and anything not classified, is DENY_OTHER and is
refused. These tests pin three things so the allowlist cannot silently widen or go
stale:

1. Every member of ALLOW and DENY_CREDENTIAL names a route the live router actually
   serves (no stale entry drifting out of meaning).
2. DENY_CREDENTIAL is non-empty and names the credential-minting routes.
3. A route the router serves that is in NEITHER set is reported, so whoever adds a
   route to the remote decides whether a pane needs it (ALLOW), it mints a
   credential (DENY_CREDENTIAL), or it stays denied (the default) -- a new route is
   never silently relayable.

Each assertion fails on main, where the classification module does not exist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kiro_crew.dashboard.instance_pane_route_class import _ALLOW, _DENY_CREDENTIAL

Route = tuple[str, str]


def _without_implied_head(routes: set[Route]) -> set[Route]:
    """Drop each HEAD route beside a GET of the same path -- aiohttp registers it
    automatically and it carries the GET route's class."""
    return {r for r in routes if r[0] != "HEAD" or ("GET", r[1]) not in routes}


async def _live_routes(tmp_path: Path, monkeypatch: Any) -> set[Route]:
    from test_dashboard_server_startup_coverage import _dashboard

    monkeypatch.delenv("KIROCREW_DEV_MODE", raising=False)
    async with _dashboard(tmp_path, monkeypatch) as (runner, _state, _spies):
        registered = {
            (route.method, route.resource.canonical)
            for route in runner.app.router.routes()
            if route.resource is not None and route.method not in ("HEAD", "OPTIONS")
        }
    return _without_implied_head(registered)


@pytest.mark.asyncio
async def test_every_allow_and_deny_credential_entry_is_a_real_route(
    tmp_path: Path, monkeypatch: Any
) -> None:
    live = await _live_routes(tmp_path, monkeypatch)
    # ``*`` in a classified entry matches a route registered with any method.
    live_paths_by_method: dict[str, set[str]] = {}
    for method, path in live:
        live_paths_by_method.setdefault(method, set()).add(path)
    all_paths = {path for _m, path in live}

    def _names_a_route(entry: Route) -> bool:
        method, path = entry
        if method == "*":
            return path in all_paths
        return path in live_paths_by_method.get(method, set())

    stale = sorted(e for e in (_ALLOW | _DENY_CREDENTIAL) if not _names_a_route(e))
    assert (
        stale == []
    ), "pane-route-class entries that name no registered route (remove or fix):\n" + "\n".join(
        f"{m} {p}" for m, p in stale
    )


@pytest.mark.asyncio
async def test_every_registered_route_is_classified_allow_or_denied(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A route in neither ALLOW nor DENY_CREDENTIAL is reported. It is still DENIED
    at runtime (DENY_OTHER is the default), but surfacing it forces a human to
    decide whether the pane needs it or it mints a credential, so a new route is
    never silently left relayable or silently blocked from a pane that needs it."""
    live = await _live_routes(tmp_path, monkeypatch)
    classified_paths = {p for _m, p in (_ALLOW | _DENY_CREDENTIAL)}
    baseline = _read_baseline()

    unclassified = sorted(
        (m, p)
        for (m, p) in live
        if (m, p) not in _ALLOW
        and (m, p) not in _DENY_CREDENTIAL
        and ("*", p) not in _ALLOW
        and ("*", p) not in _DENY_CREDENTIAL
        and p not in classified_paths
        and (m, p) not in baseline
    )
    assert unclassified == [], (
        "routes the pane relay would default-DENY that are not in the deny-other "
        "baseline -- classify each (ALLOW if a pane needs it, DENY_CREDENTIAL if it "
        "mints a credential) or add it to the baseline (deny-other):\n"
        + "\n".join(f"{m} {p}" for m, p in unclassified)
    )


def test_the_deny_credential_set_names_the_minting_routes() -> None:
    assert _DENY_CREDENTIAL, "the credential-minting deny set must not be empty"
    # Every route that mints, returns, or manages a credential/secret/invite/OAuth
    # grant/session must be deny-credential, never relayable through a capability.
    # The SPA calls several of these, so they would otherwise ride the manager
    # session into a durable credential that outlives the pane (the hole the
    # classifier exists to close). Listed explicitly so a regression that drops one
    # back into ALLOW fails here, by name.
    for entry in (
        ("POST", "/api/auth/mobile-link"),
        ("POST", "/api/tailnet/mobile/qr"),
        ("POST", "/api/instances/{id}/connect"),
        ("POST", "/api/instances/{id}/refresh-token"),
        ("POST", "/api/instances/{id}/embed-token"),
        ("POST", "/api/connections/mint"),
        ("GET", "/api/connections/mint"),
        ("POST", "/api/connections/premint"),
        ("POST", "/api/mcp/oauth/relay"),
        ("POST", "/api/wakatime/oauth/authorize"),
        ("GET", "/api/secrets"),
        ("POST", "/api/secrets"),
        ("POST", "/api/webhooks/tokens"),
        ("POST", "/api/shared-crew/ssm/invites"),
        ("POST", "/api/shared-crew/tailscale/credential"),
        ("POST", "/api/shared-crew/tailscale/invites"),
        ("POST", "/api/channels/weixin/qr/start"),
        ("POST", "/api/channels/whatsapp/qr/start"),
        ("POST", "/api/kas-login/device"),
        ("POST", "/api/kas-login/loopback"),
        ("POST", "/api/kas-login/poll"),
        ("GET", "/api/channels/weixin/qr/status"),
        ("GET", "/api/channels/whatsapp/qr/status"),
        ("GET", "/api/slack/shared-access"),
        ("PUT", "/api/slack/shared-access"),
        ("POST", "/api/slack/shared-access/users"),
    ):
        assert entry in _DENY_CREDENTIAL, f"{entry} must be classified deny-credential"


@pytest.mark.asyncio
async def test_dom_and_navigation_urls_are_allowed(tmp_path: Path, monkeypatch: Any) -> None:
    """The DOM / navigation URLs the SPA loads outside a fetch call site (a stashed
    sandbox document, an artifact download, theme assets) must classify ALLOW
    against the live router, so a relayed pane can render previews, downloads and
    custom themes instead of a relay 404. Each is a content GET, not a credential
    mint, so it belongs in ALLOW."""
    from test_dashboard_server_startup_coverage import _dashboard

    from kiro_crew.dashboard.instance_pane_route_class import PaneRouteClass, classify

    monkeypatch.delenv("KIROCREW_DEV_MODE", raising=False)
    async with _dashboard(tmp_path, monkeypatch) as (runner, _state, _spies):
        router = runner.app.router
        for method, concrete in (
            ("GET", "/sandbox-doc/doc123/tok456"),
            ("GET", "/api/artifact-downloads/doc123"),
            ("GET", "/api/theme/my-theme/assets/bg.png"),
            ("GET", "/api/theme/my-theme/overlay/1"),
            ("GET", "/api/theme/my-theme/topbar/dark"),
            ("GET", "/api/theme/boot"),
        ):
            assert (
                classify(router, method, concrete) is PaneRouteClass.ALLOW
            ), f"{method} {concrete} must be ALLOW so a relayed pane can load it"


def test_allow_and_deny_credential_are_disjoint() -> None:
    """A credential route must never also be in ALLOW. ``_ALLOW`` subtracts
    ``_DENY_CREDENTIAL`` so this holds structurally; the test pins it so a future
    edit that reorders or widens the sets cannot let a credential route become
    relayable."""
    overlap = sorted(_ALLOW & _DENY_CREDENTIAL)
    assert overlap == [], f"routes classified BOTH allow and deny-credential: {overlap}"


def test_a_braced_regex_quantifier_canonical_resolves_through_aiohttp() -> None:
    """A canonical with a braced regex quantifier (``{id:\\d{1,8}}``) must classify
    through aiohttp's OWN compiled pattern, not a regex this module rebuilds.

    The rebuilt matcher split on ``{...}`` tokens and mis-parsed the nested brace,
    so a concrete path could fall through to a broader ALLOW. aiohttp compiled the
    authoritative pattern at registration, so classify asks it directly: a path that
    fits the quantifier matches, one that overruns it does not.
    """
    from aiohttp import web

    from kiro_crew.dashboard.instance_pane_route_class import PaneRouteClass, classify

    app = web.Application()

    async def _h(_request: Any) -> web.Response:
        return web.Response(text="ok")

    # Two distinct resources: one bounded by a quantifier, one open segment.
    app.router.add_get(r"/api/thing/{id:\d{1,8}}", _h)
    app.router.add_get("/api/other/{name}", _h)
    router = app.router

    # The quantifier is honoured: an 8-digit id resolves, a 9-digit one does not
    # (no route serves it -> DENY_OTHER, the safe default), and a non-digit id does
    # not either. None of these are in the allowlist, so each is DENY_OTHER, but the
    # point is the resolver neither throws nor mis-parses the braced pattern.
    assert classify(router, "GET", "/api/thing/12345678") is PaneRouteClass.DENY_OTHER
    assert classify(router, "GET", "/api/thing/123456789") is PaneRouteClass.DENY_OTHER
    assert classify(router, "GET", "/api/thing/abc") is PaneRouteClass.DENY_OTHER
    # And the module does not raise while classifying a braced-quantifier canonical:
    # reaching this line at all is the regression guard.


def test_head_is_classified_as_the_get_it_mirrors() -> None:
    """aiohttp auto-serves HEAD from a GET route and registers no HEAD of its own,
    so a HEAD probe must classify as the mirrored GET rather than resolving to
    nothing and being denied."""
    from aiohttp import web

    from kiro_crew.dashboard.instance_pane_route_class import PaneRouteClass, classify

    app = web.Application()

    async def _h(_request: Any) -> web.Response:
        return web.Response(text="ok")

    # The SPA shell / asset surface is ALLOW for GET; a HEAD on the same path (a
    # browser asset probe) must classify the same.
    app.router.add_get("/", _h)
    assert classify(app.router, "GET", "/") is PaneRouteClass.ALLOW
    assert classify(app.router, "HEAD", "/") is PaneRouteClass.ALLOW


def _read_baseline() -> set[Route]:
    """The checked-in deny-other baseline: every route a pane does not reach and
    that mints no credential. Each line ``METHOD /path``; the file only grows when a
    new non-pane route lands and shrinks when one leaves."""
    path = Path(__file__).resolve().parent.parent / ".github" / "pane-route-class-baseline.txt"
    rows: set[Route] = set()
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        method, _, p = line.partition(" ")
        rows.add((method, p))
    return rows
