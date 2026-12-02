"""A restart of the gateway and a worktree removal's lease never both go ahead.

A restart's successor reaps every app backend, so a restart that lands while one runs
``git worktree remove`` cuts it half way. Each in-gateway restart reads the removal
leases after its last await and claims the restart with no await between
(``updates_apply._removal_refusal``), and the lease route grants none while a restart
runs (``updates_apply._restart_running``), both on the one loop:

* ``POST /api/restart`` (Settings → About, the updater, Dev Fleet's page) answers
  ``409 removal_in_progress`` and writes a denied ``update.restart`` row;
* a lease taken while that restart awaits its own target check refuses it;
* once a restart has claimed, the lease route grants nothing;
* ``_restart_gateway`` refuses at its claim, for the callers that skip the route;
* Slack's ``/kirocrew restart`` refuses the same way and claims for its teardown.

Owning specs: docs/system-specs/modules/learn-cron-dashboard.md (the restart's
refusals), docs/system-specs/modules/app-kit-platform.md § 52 and
docs/system-specs/modules/dev-fleet.md (the leases).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import kiro_crew.sel as sel_module
from kiro_crew.apps import core_route_grants
from kiro_crew.dashboard.handlers import gateway_cutover as routes
from kiro_crew.dashboard.handlers import updates_apply
from kiro_crew.gateway_cutover import cutover, leases
from kiro_crew.slack import events_slash

OWNER = "owner-subject"
APP = "some-app"
REFUSED = {
    "ok": False,
    "code": "removal_in_progress",
    "error": (
        "Cannot restart: a worktree removal is in progress. Restart again once it has finished."
    ),
}


class _RecordingSel:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def log_api_access(self, *args: Any, **kwargs: Any) -> None:
        self.rows.append(kwargs)

    def log_tool_invocation(self, *args: Any, **kwargs: Any) -> None:
        self.rows.append(kwargs)


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> _RecordingSel:
    recorder = _RecordingSel()
    monkeypatch.setattr(routes, "sel", lambda: recorder)
    monkeypatch.setattr(sel_module, "sel", lambda: recorder)
    monkeypatch.setattr(events_slash, "sel", lambda: recorder)
    return recorder


@pytest.fixture(autouse=True)
def fresh_leases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(leases, "_REMOVAL_LEASES", {})
    monkeypatch.setattr(leases, "_POD_STARTS", {})
    monkeypatch.setattr(cutover, "_MAKE_LIVE_COMMITTED", False)


@pytest.fixture
def restart_calls(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The restart's target resolves, and the restart task's own run is a stand-in."""
    monkeypatch.setattr(
        updates_apply, "_resolve_restart_target", AsyncMock(return_value=(None, "/py", None))
    )
    run = AsyncMock(return_value=False)
    monkeypatch.setattr(updates_apply, "_restart_gateway", run)
    monkeypatch.setattr(core_route_grants, "app_holds_exact_entry", lambda app, path: True)
    return run


def _state() -> SimpleNamespace:
    return SimpleNamespace(
        owner_id=OWNER,
        _gateway_restart_in_progress=False,
        _gateway_restart_task=None,
        _background_tasks=set(),
        progress=[],
    )


@contextlib.asynccontextmanager
async def _gateway(state: SimpleNamespace) -> AsyncIterator[TestClient]:
    """``POST /api/restart`` and the lease route on one app, so both see one state."""

    @web.middleware
    async def auth(request: web.Request, handler: Any) -> web.StreamResponse:
        if request.headers.get("X-Test-Caller") == "app":
            request["app"] = APP
            request["user"] = f"app:{APP}"
        else:
            request["app"] = ""
            request["user"] = OWNER
            request["is_dashboard_user"] = True
        return await handler(request)

    app = web.Application(middlewares=[auth])
    app["state"] = state
    routes.register(app)
    app.router.add_post("/api/restart", updates_apply.api_gateway_restart)
    async with TestClient(TestServer(app)) as client:
        try:
            yield client
        finally:
            task = state._gateway_restart_task
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)


async def _restart(client: TestClient) -> tuple[int, dict[str, Any]]:
    resp = await client.post("/api/restart", json={"force": True})
    return resp.status, await resp.json()


async def _take_lease(client: TestClient) -> dict[str, Any]:
    resp = await client.post(
        routes.LEASE_PATH, json={"path": "/wt/feat"}, headers={"X-Test-Caller": "app"}
    )
    assert resp.status == 200
    return await resp.json()


@pytest.mark.asyncio
async def test_a_restart_during_a_removal_is_refused_with_a_denied_row(
    audit, restart_calls
) -> None:
    token = cutover.acquire_removal_lease("/wt/rm-me")
    assert token is not None
    state = _state()
    async with _gateway(state) as client:
        assert await _restart(client) == (409, REFUSED)
        assert state._gateway_restart_task is None
        restart_calls.assert_not_awaited()
        denied = [r for r in audit.rows if r.get("operation") == "update.restart"]
        assert denied == [
            {
                "caller": OWNER,
                "operation": "update.restart",
                "outcome": "denied",
                "source": "dashboard",
                "resources": "removal_in_progress",
            }
        ]
        leases.release_removal_lease(token)
        status, body = await _restart(client)
        assert (status, body) == (200, {"ok": True, "status": "restarting"})


@pytest.mark.asyncio
async def test_a_lease_taken_while_the_restart_awaits_its_target_refuses_the_restart(
    audit, restart_calls, monkeypatch
) -> None:
    """The check runs after the restart's last await: a lease the route granted while
    the restart was awaiting is seen, and the restart starts no task."""
    granted: list[str | None] = []

    async def resolve(*_a: Any, **_k: Any) -> tuple[None, str, None]:
        granted.append(cutover.acquire_removal_lease("/wt/feat"))
        return None, "/py", None

    monkeypatch.setattr(updates_apply, "_resolve_restart_target", resolve)
    state = _state()
    async with _gateway(state) as client:
        assert await _restart(client) == (409, REFUSED)
    assert granted and granted[0] is not None
    assert state._gateway_restart_task is None


@pytest.mark.asyncio
async def test_no_lease_is_granted_once_a_restart_has_claimed(audit, restart_calls) -> None:
    state = _state()
    async with _gateway(state) as client:
        status, body = await _restart(client)
        assert (status, body) == (200, {"ok": True, "status": "restarting"})
        assert updates_apply._restart_running(state)
        assert await _take_lease(client) == {"ok": True, "granted": False, "token": None}
        assert not leases.removal_in_progress()
    outcomes = [r["outcome"] for r in audit.rows if r.get("operation") == routes.LEASE_OPERATION]
    assert outcomes == ["refused"]


@pytest.mark.asyncio
async def test_the_restarts_own_claim_refuses_during_a_removal() -> None:
    """The callers that skip the route (the bind-address refresh) meet the same check."""
    token = cutover.acquire_removal_lease("/wt/rm-me")
    assert token is not None
    progress: list[tuple[str, str]] = []
    state = SimpleNamespace(
        _gateway_restart_in_progress=False,
        push_update_progress=lambda step, detail="": progress.append((step, detail)),
    )
    assert await asyncio.wait_for(updates_apply._restart_gateway(state), 5) is False
    assert progress == [("error", REFUSED["error"])]
    assert state._gateway_restart_in_progress is False


@pytest.mark.asyncio
async def test_slacks_restart_is_refused_during_a_removal(audit, monkeypatch) -> None:
    monkeypatch.setattr(events_slash, "is_owner", lambda user: user == "U_OWNER")
    monkeypatch.setenv("INVOCATION_ID", "unit-test")
    approved = AsyncMock(side_effect=AssertionError("no restart during a removal"))
    monkeypatch.setattr(events_slash, "_restart_approved", approved)
    token = cutover.acquire_removal_lease("/wt/rm-me")
    assert token is not None
    respond = AsyncMock()
    orch = MagicMock()
    orch.dashboard_state = _state()
    await asyncio.wait_for(events_slash._handle_restart(orch, "U_OWNER", "", respond), 5)
    approved.assert_not_awaited()
    respond.assert_awaited_once()
    assert "worktree removal" in respond.await_args.args[0]
    assert [(r["outcome"], r["resources"]) for r in audit.rows] == [
        ("denied", "user=U_OWNER,reason=removal_in_progress")
    ]
    assert orch.dashboard_state._gateway_restart_in_progress is False


@pytest.mark.asyncio
async def test_slacks_restart_holds_the_claim_the_lease_route_reads(audit, monkeypatch) -> None:
    """While Slack's restart tears down, no lease is granted; a teardown that raises
    instead of exiting gives the claim back."""
    monkeypatch.setattr(events_slash, "is_owner", lambda user: user == "U_OWNER")
    monkeypatch.setenv("INVOCATION_ID", "unit-test")
    state = _state()
    seen: list[bool] = []

    async def approved(*_a: Any) -> None:
        seen.append(updates_apply._restart_running(state))
        raise RuntimeError("the teardown failed before the exit")

    monkeypatch.setattr(events_slash, "_restart_approved", approved)
    orch = MagicMock()
    orch.dashboard_state = state
    with pytest.raises(RuntimeError):
        await asyncio.wait_for(events_slash._handle_restart(orch, "U_OWNER", "", AsyncMock()), 5)
    assert seen == [True]
    assert state._gateway_restart_in_progress is False
