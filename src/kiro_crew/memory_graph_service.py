"""Keep each store's memory graph layout built and current, for the dashboard.

One :class:`StoreGraph` per store database, from :func:`graph_for`:

* :meth:`StoreGraph.refresh` is called (in a worker thread) before each graph
  read. It starts a full build in a child process when the layout file is
  missing, stale or drifted, adopts a finished build, and otherwise brings the
  file up to date with the store: rows written since the last look are placed,
  rows forgotten are removed, and a row that gained a vector (the embedding
  backfill) moves to its place. No memory write path calls into the graph, so
  a graph failure can never fail a write.
* :func:`start_due_build` is called by the gateway's paced memory loop once boot
  work has settled. It adopts the builds of these stores that have exited, then
  starts the build of the first open store that has memories and no usable
  layout, so the first open after an update that changed the layout's version
  finds it built. It asks each store once per process and never while another
  build runs, so at most one build child runs from it.
* A build child exits once its stdin pipe, which this process writes, closes,
  or once this process's pid, which it was given, is gone
  (:mod:`kiro_crew.memory_graph_build_child`, which states the worst case: one
  child finishing its one build, adopted by nobody, only across an in-place
  restart while a forked copy of the gateway still holds the pipe).
  :func:`stop_builds`, on the normal stop, ends the children sooner and removes
  their files; nothing depends on it.
* The look is cheap when nothing changed: it compares the store files' stat
  (database and WAL) with the last one it reconciled against.
* Each row's weight is recall's own weight for it
  (:func:`kiro_crew.vector_memory_runtime.episodic_search.recall_weight`),
  refreshed on a new day or when the tier's decay rates change. Facts and lessons do not fade,
  and neither does any row of a V2 store (:func:`kiro_crew.memory_decay.applies`).
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kiro_crew import memory_graph_layout as gl
from kiro_crew import shutdown_event
from kiro_crew._sqlite_compat import sqlite3
from kiro_crew.memory_graph_files import (
    BUILDING_SUFFIX,
    GRAPH_LAYOUT_FILE,
    STATUS_BUILDING,
    STATUS_READY,
    building_name,
)
from kiro_crew.memory_graph_sidecar import LayoutSidecar, PlaceItem
from kiro_crew.memory_stores import DEFAULT_MEMORY_STORE, MEMORY_STORES_DIR_NAME
from kiro_crew.sqlite_uri import read_only_uri

logger = logging.getLogger(__name__)

#: Seconds before a failed build is tried again.
BUILD_RETRY_SECS = 60.0
#: A store whose rows without a vector fell this recently is still embedding:
#: its drift waits, so the layout is rebuilt once when embedding stops, not on
#: every fifth of it.
EMBEDDING_QUIET_SECS = 120.0
#: The clock embedding progress is timed on (tests replace it).
_embedding_clock = time.monotonic
#: Rows read per fetch while reconciling.
_CHUNK = 1024

#: Live rows: ``(layout id, kind, vector fingerprint)``, where the fingerprint
#: is :func:`kiro_crew.memory_graph_layout.vector_fingerprint` computed in SQL.
#: Experiences are keyed by id, facts and lessons by key, as the build keys them.
_LIVE_SQL = (
    "SELECT id, 'episode', COALESCE(hex(substr(embedding, 1, 16)), '') "
    "FROM episodic_memories WHERE is_deleted = 0 UNION ALL "
    "SELECT key, CASE WHEN key LIKE 'lesson.%' THEN 'lesson' ELSE 'fact' END, "
    "COALESCE(hex(substr(embedding, 1, 16)), '') FROM semantic_memory WHERE is_deleted = 0"
)


#: Whether the store holds any live row the build lays out.
_ANY_ROW_SQL = (
    "SELECT EXISTS (SELECT 1 FROM episodic_memories WHERE is_deleted = 0) "
    "OR EXISTS (SELECT 1 FROM semantic_memory WHERE is_deleted = 0)"
)


def _store_name(db_path: Path) -> str:
    """The store's name for a log line, read off its path: a bot store's
    database is ``memory_stores/<name>/memory.db``, the Global one is not."""
    if db_path.parent.parent.name == MEMORY_STORES_DIR_NAME:
        return db_path.parent.name
    return DEFAULT_MEMORY_STORE


def _files_stamp(db_path: Path) -> tuple:
    out: list[tuple[int, int, int] | None] = []
    for name in (db_path, Path(f"{db_path}-wal")):
        try:
            st = os.stat(name)
            out.append((st.st_ino, st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def _drop_unadopted_builds(store_dir: Path) -> None:
    """Remove every unadopted build file (and its SQLite journals) in *store_dir*.

    Called only as a new build starts, while this process holds the store's
    lock, so no build of ours still needs one. A file an old build child still
    holds open is left for the next start (Windows refuses the unlink)."""
    for p in store_dir.glob(f".{GRAPH_LAYOUT_FILE}.*{BUILDING_SUFFIX}*"):
        try:
            p.unlink()
        except OSError:
            logger.debug("memory graph: could not remove the old build file %s", p.name)


def _remove_output(out: Path) -> None:
    """Remove a build's output and the one side file its writes make: the child's
    connections use SQLite's default ``delete`` journal, ``<out>-journal``."""
    for p in (out, Path(f"{out}-journal")):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            # Windows can refuse while the handle closes; the next build's
            # start drops it (_drop_unadopted_builds).
            logger.debug("memory graph: could not remove the build file %s", p.name)


def _close_pipe(proc: Any) -> None:
    """Close this process's end of a build child's stdin pipe (it holds the child)."""
    pipe = getattr(proc, "stdin", None)
    if pipe is not None:
        try:
            pipe.close()
        except OSError:
            pass


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(read_only_uri(db_path.resolve()), uri=True)


@dataclass
class _Build:
    proc: Any
    out: Path


class StoreGraph:
    """The layout of one store database and the work that keeps it current."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.name = _store_name(self.db_path)
        self.sidecar = LayoutSidecar(gl.sidecar_path(self.db_path))
        self._lock = threading.Lock()
        self._build: _Build | None = None
        self._failed_at = 0.0
        self._stamp: tuple | None = None
        self._weights_key: tuple | None = None
        self._width: tuple[tuple, int | None] | None = None
        #: Rows with no vector at the last reconcile, and when that count last fell.
        self._unembedded: int | None = None
        self._embedded_at = 0.0
        #: Whether :meth:`start_if_due` has looked at this store yet.
        self._start_asked = False

    # --- the one entry point ---------------------------------------------

    def refresh(self, tier: Any, now: datetime | None = None) -> str:
        """Bring the layout up to date; return :data:`STATUS_READY` or
        :data:`STATUS_BUILDING`. Blocking: call it from a worker thread."""
        now = now or datetime.now(tz=timezone.utc)
        with self._lock:
            # While a build runs, a usable older file keeps serving and
            # reconciling; the finished build is reconciled again on adoption.
            building = self._build is not None and not self._finish_build(tier, now)
            stamp = _files_stamp(self.db_path)
            if not building and self._needs_rebuild(stamp):
                if not (self._failed_at and time.monotonic() - self._failed_at < BUILD_RETRY_SECS):
                    self._start_build()
            if self.sidecar.meta() is None:
                return STATUS_BUILDING
            if stamp != self._stamp:
                self._reconcile(tier, now)
                self._stamp = stamp
            elif self._weights_key != self._weight_key(tier, now):
                self._refresh_weights(tier, now)
            return STATUS_READY

    def due_to_ask(self) -> bool:
        """Whether :meth:`start_if_due` would look at this store at all: not yet
        asked, no build of its own, and no failed build on record."""
        return not self._start_asked and self._build is None and not self._failed_at

    def start_if_due(self, name: str, allowed: Callable[[str], bool]) -> bool:
        """Start a full build when the store has memories and no usable layout,
        once per process; True when one started. *allowed(name)* is asked last,
        only for a store that would be built. Blocking: call it from a worker
        thread.

        A store with a failed build on record is left alone: the retry stays on
        the graph read's clock (:data:`BUILD_RETRY_SECS`).
        """
        with self._lock:
            if not self.due_to_ask():
                return False
            self._start_asked = True
            if not self._needs_rebuild(_files_stamp(self.db_path)) or not self._has_rows():
                return False
            if not allowed(name):
                return False
            return self._start_build()

    def exited(self) -> bool:
        """Whether this store has a build whose child has exited."""
        build = self._build
        return build is not None and build.proc.poll() is not None

    def finish_if_exited(self, tier: Any, now: datetime) -> bool:
        """Adopt or drop this store's build once its child has exited, as a graph
        read does; True when one was finished. *tier* is the open store, the
        object a graph read passes, for the reconcile after adoption."""
        with self._lock:
            return self._build is not None and self._finish_build(tier, now)

    def building(self) -> bool:
        """Whether a build child of this store is still running."""
        build = self._build
        return build is not None and build.proc.poll() is None

    # --- full builds -------------------------------------------------------

    def _needs_rebuild(self, stamp: tuple) -> bool:
        embedding = _embedding_clock() - self._embedded_at < EMBEDDING_QUIET_SECS
        return self.sidecar.needs_rebuild(self._width_at(stamp), hold_drift=embedding)

    def _has_rows(self) -> bool:
        try:
            db = _connect_ro(self.db_path)
        except sqlite3.Error:
            return False
        try:
            return bool(db.execute(_ANY_ROW_SQL).fetchone()[0])
        except sqlite3.Error:
            return False
        finally:
            db.close()

    def _start_build(self) -> bool:
        """Spawn the build child, unless the stop signal is set; True when one
        started. Called with this store's lock held: the one place a child is
        spawned, so this rule covers the background pass and a graph read alike.

        The rule is that no new child is admitted after the process-wide stop
        signal (``shutdown_event``), which a worker thread can read. Not every
        stop sets it (the ``finally`` of ``process_entry.run_gateway`` stops
        memory without it), and a committed in-place restart does not set it: a
        child admitted then ends when the gateway exits or execs, or, in the
        worst case :mod:`kiro_crew.memory_graph_build_child` states, after its
        one build, adopted by nobody.

        Each attempt writes its own work file (the pid and 64 random bits), so a
        child left from before an in-place restart, which keeps the pid, writes a
        file this gateway never adopts.
        """
        if shutdown_event.is_set():
            return False
        out = self.sidecar.path.with_name(building_name(f"{os.getpid()}.{secrets.token_hex(8)}"))
        # A build an earlier attempt started and never adopted (a restart or a
        # crash mid-build) left its work file: drop every such file, whatever
        # attempt named it, before writing a new one.
        _drop_unadopted_builds(self.sidecar.path.parent)
        self._build = _Build(gl.spawn_rebuild(self.db_path, out), out)
        return True

    def _finish_build(self, tier: Any, now: datetime) -> bool:
        """True once no build is running (adopting a finished one first)."""
        assert self._build is not None
        rc = self._build.proc.poll()
        if rc is None:
            return False
        build, self._build = self._build, None
        _close_pipe(build.proc)
        # Only exit 0 on this gateway's own process handle is adopted: a watcher
        # that sees the gateway gone exits OWNER_GONE_EXIT, so a half-written file
        # is never served.
        if rc == 0 and build.out.exists():
            # The child files its own time in the built file's meta
            # (:func:`kiro_crew.memory_graph_layout.build_sidecar`).
            built = LayoutSidecar(build.out).meta() or {}
            logger.info(
                "memory graph layout of store %s built: %s rows in %s s, %s bytes",
                self.name,
                built.get("n"),
                built.get(gl.BUILD_SECONDS),
                build.out.stat().st_size,
            )
            self.sidecar.adopt(build.out)
            self._failed_at = 0.0
            # Stamp first: a write that lands during the reconcile changes the
            # files after this stamp, so the next read reconciles it.
            stamp = _files_stamp(self.db_path)
            self._reconcile(tier, now)
            self._stamp = stamp
        else:
            logger.warning("memory graph build for store %s exited %s", self.name, rc)
            self._failed_at = time.monotonic()
            _remove_output(build.out)
        return True

    def wait_for_build(self, timeout: float) -> None:
        """Block until a running build exits (tests and the CLI)."""
        build = self._build
        if build is not None:
            build.proc.wait(timeout=timeout)

    def stop(self) -> None:
        """End a running build and remove its half-written file with its journal."""
        with self._lock:
            build, self._build = self._build, None
        if build is None:
            return
        if build.proc.poll() is None:
            # The child is a plain Python process with no children of its own
            # and no group of its own: Popen.kill() ends it on every platform
            # (TerminateProcess on Windows), and wait() collects it.
            build.proc.kill()
            try:
                build.proc.wait(timeout=10)
            finally:
                _close_pipe(build.proc)
                _remove_output(build.out)
            return
        _close_pipe(build.proc)
        _remove_output(build.out)

    def _width_at(self, stamp: tuple) -> int | None:
        """The store's vector width, read again only when its files changed: the
        query scans the store, and every graph request asks."""
        if self._width is None or self._width[0] != stamp:
            self._width = (stamp, self._store_width())
        return self._width[1]

    def _store_width(self) -> int | None:
        try:
            db = _connect_ro(self.db_path)
        except sqlite3.Error:
            return None
        try:
            return gl._store_width(db) or None
        finally:
            db.close()

    # --- incremental upkeep ------------------------------------------------

    def _reconcile(self, tier: Any, now: datetime) -> None:
        """Place rows the file lacks or that gained a vector; drop forgotten rows."""
        if self.sidecar.meta() is None:
            return
        db = _connect_ro(self.db_path)
        try:
            live = {str(rid): (kind, fp) for rid, kind, fp in db.execute(_LIVE_SQL)}
        finally:
            db.close()
        unembedded = sum(1 for _kind, fp in live.values() if not fp)
        if self._unembedded is not None and unembedded < self._unembedded:
            self._embedded_at = _embedding_clock()
        self._unembedded = unembedded
        filed = self.sidecar.fingerprints()
        gone = [rid for rid in filed if rid not in live]
        # New rows, and rows whose vector appeared or changed. A row whose vector
        # went away keeps its place: where it sat is still its best place.
        todo = [
            (rid, kind)
            for rid, (kind, fp) in live.items()
            if rid not in filed or (fp and fp != filed[rid])
        ]
        if gone:
            self.sidecar.remove(gone)
        if todo:
            self.sidecar.place(self._items(todo))
        self._refresh_weights(tier, now)

    def _items(self, rows: list[tuple[str, str]]) -> list[PlaceItem]:
        """The vector and tags of each ``(id, kind)``, read from the store."""
        epi = [rid for rid, kind in rows if kind == "episode"]
        sem = [rid for rid, kind in rows if kind != "episode"]
        found: dict[str, tuple[bytes | None, object]] = {}
        db = _connect_ro(self.db_path)
        try:
            for ids, sql in (
                (
                    epi,
                    "SELECT id, embedding, tags FROM episodic_memories WHERE is_deleted = 0 AND id IN",
                ),
                (
                    sem,
                    "SELECT key, embedding, NULL FROM semantic_memory WHERE is_deleted = 0 AND key IN",
                ),
            ):
                for s in range(0, len(ids), 500):
                    part = ids[s : s + 500]
                    for rid, blob, tags in db.execute(f"{sql} ({','.join('?' * len(part))})", part):
                        found[str(rid)] = (blob, tags)
        finally:
            db.close()
        return [
            PlaceItem(rid, kind, found[rid][0], found[rid][1]) for rid, kind in rows if rid in found
        ]

    @staticmethod
    def _weight_key(tier: Any, now: datetime) -> tuple:
        return (
            now.date().isoformat(),
            getattr(tier, "_decay_default", None),
            tuple(sorted(getattr(tier, "_decay_by_tag", {}).items())),
        )

    def _refresh_weights(self, tier: Any, now: datetime) -> None:
        from kiro_crew import memory_decay
        from kiro_crew.vector_memory_runtime.episodic_search import recall_weight

        # A V2 store does not fade experiences, so none of them fades here either.
        fades = memory_decay.applies(tier)
        weights: dict[str, float] = {}
        db = _connect_ro(self.db_path)
        db.row_factory = sqlite3.Row
        try:
            cur = db.execute(
                "SELECT id, importance, tags, created_at FROM episodic_memories WHERE is_deleted = 0"
            )
            while rows := cur.fetchmany(_CHUNK):
                for row in rows:
                    weights[str(row["id"])] = recall_weight(tier, row, now) if fades else 1.0
        finally:
            db.close()
        self.sidecar.set_weights(weights)
        self._weights_key = self._weight_key(tier, now)


def node_labels(db_path: Path, nodes: list[dict]) -> dict[str, str]:
    """The full label text per node, read from the store: an experience's text,
    a lesson's rule, a fact's ``key = value``. Unredacted and uncut: the route
    redacts the whole text first and then cuts it to :data:`~kiro_crew.memory_graph_files.LABEL_CHARS`, so a
    secret that straddles the cut is never left half-redacted."""
    import json

    from kiro_crew.vector_memory_runtime.lessons import _lesson_display_text

    epi = [n["id"] for n in nodes if n["kind"] == "episode"]
    sem = [n["id"] for n in nodes if n["kind"] != "episode"]
    out: dict[str, str] = {}
    db = _connect_ro(Path(db_path))
    try:
        for s in range(0, len(epi), 500):
            part = epi[s : s + 500]
            q = f"SELECT id, text FROM episodic_memories WHERE id IN ({','.join('?' * len(part))})"
            for rid, text in db.execute(q, part):
                out[str(rid)] = str(text or "")
        for s in range(0, len(sem), 500):
            part = sem[s : s + 500]
            q = f"SELECT key, value_json FROM semantic_memory WHERE key IN ({','.join('?' * len(part))})"
            for key, raw in db.execute(q, part):
                try:
                    value = json.loads(raw) if isinstance(raw, str) else raw
                except ValueError:
                    value = raw
                if str(key).startswith("lesson."):
                    text = _lesson_display_text(value) or str(value)
                else:
                    text = f"{key} = {value if isinstance(value, str) else json.dumps(value)}"
                out[str(key)] = text
    finally:
        db.close()
    return out


_GRAPHS: dict[str, StoreGraph] = {}
_GRAPHS_LOCK = threading.Lock()


def graph_for(db_path: Path) -> StoreGraph:
    """The one :class:`StoreGraph` for the store database at *db_path*."""
    key = os.path.realpath(db_path)
    with _GRAPHS_LOCK:
        graph = _GRAPHS.get(key)
        if graph is None:
            graph = _GRAPHS[key] = StoreGraph(Path(db_path))
        return graph


def start_due_build(
    stores: Sequence[tuple[str, Any]],
    allowed: Callable[[str], bool] = lambda _name: True,
    admitted: Callable[[str], bool] = lambda _name: True,
) -> bool:
    """One background pass over *stores*: ``(name, open store)`` pairs, the Global
    store first. True when a build started. Blocking: call it from a worker thread.

    *admitted(name)* is the caller's store resolver check. It is asked only when
    the pass is about to act on a store: before a finished build is adopted and
    before a store is first probed (the probe and the start run together under
    the store's lock). A store already asked with no build to finish costs no
    check. A store it refuses is not touched this pass.

    First every build of these stores whose child has exited is finished as a
    graph read finishes it (:meth:`StoreGraph.finish_if_exited`), so a build this
    pass started is adopted, logged and released with no graph read. Then, unless
    a build of any store is running, the first store that has memories and no
    usable layout starts its build; *allowed* takes the store's name. Each store is
    asked once per process, so a caller on a timer starts each store's build at
    most once.

    The one-at-a-time limit covers only the builds this pass starts. A graph read
    of a store whose layout is missing starts its build at once, beside a
    background build of another store: a person is waiting for it, and queueing
    it would put another store's whole build (up to about 50 s) in front of them.
    The overlap costs one more core and 300-400 MB for the length of one build.
    """
    now = datetime.now(tz=timezone.utc)
    for name, tier in stores:
        graph = graph_for(Path(tier._db_path))
        if graph.exited() and admitted(name):
            graph.finish_if_exited(tier, now)
    with _GRAPHS_LOCK:
        graphs = list(_GRAPHS.values())
    if any(graph.building() for graph in graphs):
        return False
    for name, tier in stores:
        graph = graph_for(Path(tier._db_path))
        if graph.due_to_ask() and admitted(name) and graph.start_if_due(name, allowed):
            return True
    return False


def stop_builds() -> None:
    """End every running build child and remove its output, each on its own, so
    one that fails to end does not keep the others running. Safe to repeat.

    The normal stop calls it so the children end now and leave no file. Nothing
    depends on it running or finishing: a child it misses exits when its pipe
    closes, its result is never adopted, and the next build's start removes its
    file.
    """
    with _GRAPHS_LOCK:
        graphs = list(_GRAPHS.values())
    for graph in graphs:
        try:
            graph.stop()
        except Exception:  # noqa: BLE001 -- the next child is still ended
            logger.warning("memory graph build of store %s not ended", graph.name, exc_info=True)


def forget_graphs() -> None:
    """Drop every cached :class:`StoreGraph`, ending its running build (tests; a
    store's removal)."""
    with _GRAPHS_LOCK:
        graphs = list(_GRAPHS.values())
        _GRAPHS.clear()
    for graph in graphs:
        graph.stop()
