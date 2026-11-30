"""The pictures a store-owned canvas holds: storage, serving and the sweep."""

from __future__ import annotations

import hashlib
import os
import struct
import time
from unittest.mock import MagicMock

import pytest
from artifacts_handlers_helpers import (  # noqa: F401 -- fixtures are requested by name
    _json_body,
    _request,
    isolated_store_fixture,
    patch_restricted_fixture,
)

from kiro_crew import artifacts as art_mod
from kiro_crew import artifacts_canvas_assets as assets_mod
from kiro_crew.artifact_store.model import ArtifactNotFoundError, ArtifactValidationError
from kiro_crew.artifacts import ArtifactStore
from kiro_crew.dashboard.handlers import artifacts as art_handlers
from kiro_crew.dashboard.handlers.artifacts_parts import canvas_assets as handlers


def _png(width: int = 3, height: int = 2, pad: int = 0) -> bytes:
    """A PNG-shaped header; only the signature and IHDR matter to the store."""
    ihdr = struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00" * (4 + pad)


def _canvas(store: ArtifactStore, slug: str = "board") -> str:
    store.create(name="Board", content="", slug=slug, kind="canvas")
    return slug


def _doc(*names: str) -> str:
    nodes = ",".join(
        f'{{"id":"n{i}","type":"file","file":"assets/{n}","x":0,"y":0,"width":9,"height":9}}'
        for i, n in enumerate(names)
    )
    return f'{{"kirocanvas":1,"nodes":[{nodes}],"edges":[]}}'


class TestAdd:
    def test_stores_a_picture_under_its_hash(self, isolated_store: ArtifactStore) -> None:
        slug = _canvas(isolated_store)
        data = _png()
        stored = isolated_store.add_canvas_asset(slug, data)
        name = f"{hashlib.sha256(data).hexdigest()}.png"
        assert stored == {
            "name": name,
            "file": f"assets/{name}",
            "mime": "image/png",
            "width": 3,
            "height": 2,
        }
        assert isolated_store.read_canvas_asset(slug, name) == (data, "image/png")

    def test_the_same_picture_twice_is_one_file(self, isolated_store: ArtifactStore) -> None:
        slug = _canvas(isolated_store)
        first = isolated_store.add_canvas_asset(slug, _png())
        second = isolated_store.add_canvas_asset(slug, _png())
        assert first == second
        folder = isolated_store._artifact_dir(slug) / "assets"
        assert len(list(folder.iterdir())) == 1

    @pytest.mark.parametrize(
        "data",
        [
            b"",
            b"<svg xmlns='http://www.w3.org/2000/svg'/>",
            b"GIF" + b"x" * 20,
            b"BM" + b"\x00" * 30,
        ],
    )
    def test_refuses_what_is_not_an_allowed_picture(
        self, isolated_store: ArtifactStore, data: bytes
    ) -> None:
        slug = _canvas(isolated_store)
        with pytest.raises(ArtifactValidationError):
            isolated_store.add_canvas_asset(slug, data)

    def test_refuses_a_picture_over_the_limit(
        self, isolated_store: ArtifactStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slug = _canvas(isolated_store)
        monkeypatch.setattr(assets_mod, "MAX_CANVAS_ASSET_BYTES", 16)
        with pytest.raises(ArtifactValidationError, match="exceeds"):
            isolated_store.add_canvas_asset(slug, _png(pad=64))

    def test_refuses_an_artifact_that_is_not_a_canvas(self, isolated_store: ArtifactStore) -> None:
        isolated_store.create(name="Doc", content="# hi", slug="doc", kind="markdown")
        with pytest.raises(ArtifactValidationError, match="not a canvas"):
            isolated_store.add_canvas_asset("doc", _png())


class TestRead:
    @pytest.mark.parametrize(
        "name",
        [
            "../meta.json",
            "..%2Fmeta.json",
            "a.png",
            "x" * 64 + ".svg",
            "/etc/passwd",
            "",
            "0" * 64 + ".png\n",
        ],
    )
    def test_a_name_that_is_not_a_stored_one_never_reaches_the_disk(
        self, isolated_store: ArtifactStore, name: str
    ) -> None:
        slug = _canvas(isolated_store)
        with pytest.raises(ArtifactNotFoundError):
            isolated_store.read_canvas_asset(slug, name)

    def test_a_missing_picture_is_not_found(self, isolated_store: ArtifactStore) -> None:
        slug = _canvas(isolated_store)
        with pytest.raises(ArtifactNotFoundError):
            isolated_store.read_canvas_asset(slug, "0" * 64 + ".png")


class TestSweep:
    def _age(self, store: ArtifactStore, slug: str, name: str) -> None:
        path = store._artifact_dir(slug) / "assets" / name
        old = time.time() - 2 * assets_mod.ASSET_SWEEP_GRACE_SECONDS
        os.utime(path, (old, old))

    def test_keeps_what_the_current_document_names(self, isolated_store: ArtifactStore) -> None:
        slug = _canvas(isolated_store)
        name = isolated_store.add_canvas_asset(slug, _png())["name"]
        isolated_store.update(slug, content=_doc(name))
        self._age(isolated_store, slug, name)
        assert isolated_store.sweep_canvas_assets(slug) == 0

    def test_keeps_what_only_an_old_version_names(self, isolated_store: ArtifactStore) -> None:
        slug = _canvas(isolated_store)
        name = isolated_store.add_canvas_asset(slug, _png())["name"]
        isolated_store.update(slug, content=_doc(name), snapshot=True)
        isolated_store.update(slug, content=_doc(), snapshot=True)
        self._age(isolated_store, slug, name)
        assert isolated_store.sweep_canvas_assets(slug) == 0
        assert isolated_store.read_canvas_asset(slug, name)[1] == "image/png"

    def test_removes_an_unreferenced_old_picture_and_keeps_a_fresh_one(
        self, isolated_store: ArtifactStore
    ) -> None:
        slug = _canvas(isolated_store)
        stale = isolated_store.add_canvas_asset(slug, _png(pad=1))["name"]
        fresh = isolated_store.add_canvas_asset(slug, _png(pad=2))["name"]
        self._age(isolated_store, slug, stale)
        assert isolated_store.sweep_canvas_assets(slug) == 1
        with pytest.raises(ArtifactNotFoundError):
            isolated_store.read_canvas_asset(slug, stale)
        assert isolated_store.read_canvas_asset(slug, fresh)[1] == "image/png"

    def test_a_pruned_version_releases_its_picture(
        self, isolated_store: ArtifactStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(art_mod, "MAX_VERSIONS", 2)
        slug = _canvas(isolated_store)
        name = isolated_store.add_canvas_asset(slug, _png())["name"]
        isolated_store.update(slug, content=_doc(name), snapshot=True)
        self._age(isolated_store, slug, name)
        for i in range(4):
            isolated_store.update(slug, content=_doc() + " " * i, snapshot=True)
        with pytest.raises(ArtifactNotFoundError):
            isolated_store.read_canvas_asset(slug, name)

    def test_keeps_a_picture_whose_path_is_json_escaped(
        self, isolated_store: ArtifactStore
    ) -> None:
        slug = _canvas(isolated_store)
        name = isolated_store.add_canvas_asset(slug, _png())["name"]
        isolated_store.update(slug, content=_doc(name).replace("assets/", "assets\\/"))
        self._age(isolated_store, slug, name)
        assert isolated_store.sweep_canvas_assets(slug) == 0
        assert isolated_store.read_canvas_asset(slug, name)[1] == "image/png"

    def test_a_document_that_is_not_json_cancels_the_sweep(
        self, isolated_store: ArtifactStore
    ) -> None:
        slug = _canvas(isolated_store)
        stale = isolated_store.add_canvas_asset(slug, _png())["name"]
        isolated_store.update(slug, content="{not json")
        self._age(isolated_store, slug, stale)
        assert isolated_store.sweep_canvas_assets(slug) == 0
        assert isolated_store.read_canvas_asset(slug, stale)[1] == "image/png"

    def test_ignores_an_artifact_that_is_not_a_canvas(self, isolated_store: ArtifactStore) -> None:
        isolated_store.create(name="Doc", content="# hi", slug="doc", kind="markdown")
        assert isolated_store.sweep_canvas_assets("doc") == 0


def _upload_request(slug: str, body: bytes, *, restricted: bool = False) -> MagicMock:
    req = _request(match={"slug": slug}, restricted=restricted)
    req.content_length = len(body)

    async def chunks(_size: int):
        for i in range(0, len(body), 100):
            yield body[i : i + 100]

    req.content.iter_chunked = chunks
    return req


@pytest.fixture(name="owner_call")
def _owner_call(monkeypatch: pytest.MonkeyPatch, patch_restricted: None) -> None:
    async def allow(_request, _operation):
        return None

    monkeypatch.setattr(art_handlers, "_non_owner_refusal", allow)


class TestHandlers:
    @pytest.mark.asyncio
    async def test_upload_then_fetch(self, isolated_store: ArtifactStore, owner_call: None) -> None:
        slug = _canvas(isolated_store)
        data = _png()
        resp = await handlers.api_canvas_asset_upload(_upload_request(slug, data))
        stored = _json_body(resp)
        assert resp.status == 200 and stored["file"] == f"assets/{stored['name']}"
        got = await handlers.api_canvas_asset_read(
            _request(match={"slug": slug, "name": stored["name"]})
        )
        assert got.status == 200 and got.body == data and got.content_type == "image/png"
        assert got.headers["X-Content-Type-Options"] == "nosniff"

    @pytest.mark.asyncio
    async def test_refuses_a_restricted_session(
        self, isolated_store: ArtifactStore, owner_call: None
    ) -> None:
        slug = _canvas(isolated_store)
        resp = await handlers.api_canvas_asset_upload(
            _upload_request(slug, _png(), restricted=True)
        )
        assert resp.status == 403
        assert not (isolated_store._artifact_dir(slug) / "assets").exists()

    @pytest.mark.asyncio
    async def test_an_oversized_body_is_refused_before_it_is_stored(
        self, isolated_store: ArtifactStore, owner_call: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slug = _canvas(isolated_store)
        monkeypatch.setattr(handlers, "MAX_CANVAS_ASSET_BYTES", 50)
        resp = await handlers.api_canvas_asset_upload(_upload_request(slug, _png(pad=200)))
        assert resp.status == 413

    @pytest.mark.asyncio
    async def test_a_body_that_lies_about_its_length_is_still_capped(
        self, isolated_store: ArtifactStore, owner_call: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slug = _canvas(isolated_store)
        monkeypatch.setattr(handlers, "MAX_CANVAS_ASSET_BYTES", 50)
        req = _upload_request(slug, _png(pad=200))
        req.content_length = None
        assert (await handlers.api_canvas_asset_upload(req)).status == 413

    @pytest.mark.asyncio
    async def test_a_wrong_file_is_a_400_and_an_unknown_canvas_a_404(
        self, isolated_store: ArtifactStore, owner_call: None
    ) -> None:
        slug = _canvas(isolated_store)
        assert (
            await handlers.api_canvas_asset_upload(_upload_request(slug, b"not an image"))
        ).status == 400
        assert (
            await handlers.api_canvas_asset_upload(_upload_request("nope", _png()))
        ).status == 404
