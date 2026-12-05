# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F339 (OWNER 2026-12-05): which lines of the task's changed model code an isolation test executed.

A pytest plugin. The gate turns it on (core/isolation.env) with ``PYTEST_PLUGINS`` naming this module and
``BRINGUP_ISOLATION_TRACE`` the files to trace (absolute paths, os.pathsep-separated): a plain safe-runner process
reads both at its start; a batch process and the resident runner run each plan entry as its own pytest.main with the
entry's environment, which reads them again (testing/batch.run_plan, testing/resident.run_env).

Only the items of a test module that declares itself an isolation test are judged (module level):
    ISOLATION_TEST = True                         every test of the file
    ISOLATION_TEST = ("test_a", "test_b")         those tests only
Each such module's hits go to the unit's results as the metric ``isolation_reach_<file stem>`` (value: lines hit;
``hits`` {file: [line, ...]}, ``traced`` [file, ...], ``tests`` [node id, ...]), next to the test's own metrics.

F341 (DeepSeek-V4.1 HS.1, 2026-12-05): what counts as reached by an isolation unit is what ran, on any thread, while
one of its items ran, plus what the process ran while it loaded a model (testing/batch.shared_model's load: the
model the unit then uses was built there, maybe in an earlier run or request). One ``Collector`` a process, started
as early as the plugin loads (a plain or batch process: at its start; the resident runner: its first traced run):
  - the thread that runs an item (and a load) traces only inside it (sys.settrace on, then off: no cost outside);
  - a ThreadPoolExecutor job (concurrent.futures' _WorkItem.run, any pool, made before or after) traces itself when
    it starts inside an item or a load, its hits counted there (no cost outside: one check a job);
  - any other thread started after the collector traces from its start (threading.settrace), its hits counted while
    an item or a load runs; ``quiet()`` (a process with no isolation item to run, or an untraced run's model call)
    takes the tracer off those threads (each at its next call) and off threads started later.
Python 3.10 cannot trace a thread that was running before the collector started (no settrace for all threads).
A pure-Python line tracer, limited to the traced files (a call outside them costs one Python call: host Python runs
2-3x slower in a traced item, as with coverage).
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

TRACE_ENV = "BRINGUP_ISOLATION_TRACE"
METRIC = "isolation_reach_"
MARK = re.compile(r"^ISOLATION_TEST\s*=\s*(?!False\b|None\b)\S", re.M)
STATE = "isolation_trace.json"  # the resident runner's process collector (its state dir): core/batch._drive_resident
_ANCHOR = "_bringup_isolation_collector"  # on sys: one a process, kept when the resident runner reloads this module
_DRIVER_ENVS = ("BRINGUP_BATCH", "BRINGUP_BATCH_CMD", "BRINGUP_RESIDENT_DIR")  # a process that runs plans


def marked(module, name: str) -> bool:
    """The test ``name`` of ``module`` is an isolation test (its ISOLATION_TEST line)."""
    v = getattr(module, "ISOLATION_TEST", None)
    if v is True:
        return True
    return isinstance(v, (tuple, list, set, frozenset)) and name in v


def targets(env=None) -> dict:
    """{real path: the path as the gate gave it} of the files to trace."""
    raw = (env if env is not None else os.environ).get(TRACE_ENV) or ""
    return {os.path.realpath(p): p for p in raw.split(os.pathsep) if p}


def runs_isolation(entry: dict, repo: Path | None = None) -> bool:
    """A batch plan entry runs a marked test file (core/batch.write_plan's ``args``)."""
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[5]
    for a in entry.get("args") or ():
        f = root / str(a).split("::")[0]
        try:
            if f.suffix == ".py" and MARK.search(f.read_text(errors="replace")):
                return True
        except OSError:
            pass
    return False


def _read(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


class Collector:
    """The process's line tracer of the traced files (one a process: ``collector``). ``window(sink)``: the lines run
    while it is open (this thread, the pool jobs started in it, the other threads) go to ``sink`` (a set of
    (code file, line)); ``load``: the lines run while a model loaded."""

    def __init__(self, files: dict):
        self.files = dict(files)  # real path -> the path as the gate gave it
        self.seen: dict = {}  # code file -> traced?
        self.active: tuple = ()  # the open windows' sinks
        self.load: set = set()
        self.pid = os.getpid()
        self.spent = False
        self.clean = _loads() == 0  # no model loaded in this process before the collector
        self.state = os.environ.get("BRINGUP_RESIDENT_DIR")
        threading.settrace(self._thread)
        self.patch()
        self.save()

    # ------------------------------------------------------------------------------------------------- tracing
    def ours(self, name: str) -> bool:
        v = self.seen.get(name)
        if v is None:
            v = self.seen[name] = os.path.realpath(name) in self.files
        return v

    def tracer(self, sinks=None):
        """A trace function: the traced files' lines into ``sinks`` (None: the windows open at each line)."""
        ours, me = self.ours, self

        def line(frame, event, arg):
            if event == "line":
                key = (frame.f_code.co_filename, frame.f_lineno)
                for s in me.active if sinks is None else sinks:
                    s.add(key)
            return line

        def call(frame, event, arg):
            return line if event == "call" and ours(frame.f_code.co_filename) else None

        return call

    def _thread(self, frame, event, arg):
        """A new thread's first event: a pool worker traces per job (patch); any other thread from now on."""
        from concurrent.futures import thread as cft

        if self.spent or getattr(threading.current_thread(), "_target", None) is cft._worker:
            sys.settrace(None)
            return None
        inner = self.tracer()

        def generic(frame, event, arg):
            if self.spent:
                sys.settrace(None)
                return None
            return inner(frame, event, arg)

        sys.settrace(generic)
        return generic(frame, event, arg)

    @contextmanager
    def window(self, sink: set):
        self.active = self.active + (sink,)
        prev = sys.gettrace()
        sys.settrace(self.tracer())
        try:
            yield sink
        finally:
            sys.settrace(prev)
            a = list(self.active)
            for k in range(len(a) - 1, -1, -1):
                if a[k] is sink:
                    del a[k]
                    break
            self.active = tuple(a)

    # ---------------------------------------------------------------------------------- pools and model loads
    def patch(self) -> None:
        """Pool jobs and testing/batch.shared_model's loads (again after a module reload: idempotent)."""
        from concurrent.futures import thread as cft

        me = self
        if not getattr(cft._WorkItem.run, "_bringup_isolation", False):
            orig_run = cft._WorkItem.run

            def run(item):
                sinks = me.active
                if not sinks:
                    return orig_run(item)
                prev = sys.gettrace()
                sys.settrace(me.tracer(sinks))
                try:
                    return orig_run(item)
                finally:
                    sys.settrace(prev)

            run._bringup_isolation = orig_run
            cft._WorkItem.run = run
        from models.demos.common.bringup.testing import batch

        if not getattr(batch.shared_model, "_bringup_isolation", False):
            orig_shared = batch.shared_model

            def shared_model(*a, load, **kw):
                if not os.environ.get(TRACE_ENV):  # an untraced run: its load is not this collector's
                    if me.clean or not me.spent:
                        me.clean = False
                        me.quiet()
                        me.save()
                    return orig_shared(*a, load=load, **kw)

                def traced(*la, **lk):
                    with me.window(me.load):
                        return load(*la, **lk)

                return orig_shared(*a, load=traced, **kw)

            shared_model._bringup_isolation = orig_shared
            batch.shared_model = shared_model

    def quiet(self) -> None:
        """No isolation item left to run here: the other threads stop tracing (each at its next call)."""
        if not self.spent:
            self.spent = True
            threading.settrace(None)
            self.save()

    def add(self, files: dict) -> None:
        new = {k: v for k, v in files.items() if k not in self.files}
        if new:
            self.files.update(new)
            self.seen.clear()
            self.clean = self.clean and _loads() == 0
            self.save()

    def save(self) -> None:
        """The resident runner's view (core/batch._drive_resident): this process, its files, whether it serves."""
        if not self.state:
            return
        rec = {"pid": self.pid, "files": sorted(self.files.values()), "clean": self.clean, "spent": self.spent}
        try:
            p = Path(self.state) / STATE
            tmp = p.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(rec) + "\n")
            os.replace(tmp, p)
        except OSError:
            pass

    def lines(self, sink: set, files: dict) -> dict:
        """{file as given: [line, ...]} of ``sink`` and the loads, for ``files`` (real path -> as given)."""
        out: dict = {}
        real: dict = {}
        for f, ln in list(sink) + list(self.load):
            r = real.get(f)
            if r is None:
                r = real[f] = os.path.realpath(f)
            if r in files:
                out.setdefault(files[r], set()).add(ln)
        return {f: sorted(v) for f, v in out.items()}


def _loads() -> int:
    b = sys.modules.get("models.demos.common.bringup.testing.batch")
    return int(b._LOADS["n"]) if b is not None else 0


def collector(files: dict | None = None) -> Collector | None:
    """This process's collector; with ``files``, started (or widened) first."""
    c = getattr(sys, _ANCHOR, None)
    if c is not None and c.pid != os.getpid():  # (a forked child)
        c = None
    if files:
        if c is None:
            c = Collector(files)
            setattr(sys, _ANCHOR, c)
        else:
            c.add(files)
            c.patch()
    return c


def stop() -> None:
    """Remove the collector from this process (selftests): no thread traces, the patched functions restored."""
    c = getattr(sys, _ANCHOR, None)
    if c is None:
        return
    c.quiet()
    from concurrent.futures import thread as cft

    orig = getattr(cft._WorkItem.run, "_bringup_isolation", None)
    if orig:
        cft._WorkItem.run = orig
    b = sys.modules.get("models.demos.common.bringup.testing.batch")
    if b is not None and getattr(b.shared_model, "_bringup_isolation", None):
        b.shared_model = b.shared_model._bringup_isolation
    delattr(sys, _ANCHOR)


def needs_fresh(d: Path, env: dict, entries: list, repo: Path | None = None) -> str | None:
    """Why a resident runner's request needs a fresh process for the tracer, or None: a traced request with an
    isolation entry is served by the process whose collector started before its model loaded, on the same files,
    and not quieted since (else its model's load and its threads ran untraced)."""
    files = targets(env)
    if not files or not any(runs_isolation(e, repo) for e in entries):
        return None
    st, status = _read(Path(d) / STATE) or {}, _read(Path(d) / "status.json") or {}
    if (
        st.get("pid") is not None
        and st.get("pid") == status.get("pid")
        and status.get("phase") in ("ready", "busy")
        and {os.path.realpath(f) for f in st.get("files") or ()} == set(files)
        and st.get("clean")
        and not st.get("spent")
    ):
        return None
    return "the isolation tracer (F339 / F341) traces from a process's start: the model's load and its threads"


class Tracer:
    """One per pytest session: each marked module's hits, from the process collector's windows around its items."""

    def __init__(self, files: dict, coll: Collector):
        self.files, self.coll = files, coll
        self.by_module: dict = {}  # module file -> (sink, [node ids])

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        mod = getattr(item, "module", None)
        if mod is None or not marked(mod, getattr(item, "originalname", None) or item.name):
            return (yield)
        sink, ids = self.by_module.setdefault(str(getattr(mod, "__file__", item.path)), (set(), []))
        ids.append(item.nodeid)
        with self.coll.window(sink):
            return (yield)

    def pytest_collection_finish(self, session):
        """A plain process with no isolation item: nothing more to trace here."""
        if any(os.environ.get(k) for k in _DRIVER_ENVS):
            return
        mods = [(getattr(i, "module", None), getattr(i, "originalname", None) or i.name) for i in session.items]
        if not any(m is not None and marked(m, name) for m, name in mods):
            self.coll.quiet()

    def pytest_sessionfinish(self, session):
        from models.demos.common.bringup.core import metrics

        for path, (sink, ids) in self.by_module.items():
            hits = self.coll.lines(sink, self.files)
            stem = os.path.splitext(os.path.basename(path))[0]
            name = METRIC + stem
            old = metrics.load(metrics.record_task()).get(metrics.suffixed(name)) or {}
            if sorted(old.get("traced") or []) == sorted(self.files.values()):  # another run of it in this gate
                for f, v in (old.get("hits") or {}).items():
                    hits[f] = sorted(set(hits.get(f) or ()) | set(v))
                ids = sorted(set(ids) | set(old.get("tests") or []))
            try:
                metrics.record(
                    name, sum(len(v) for v in hits.values()), hits=hits, traced=sorted(self.files.values()), tests=ids
                )
            except Exception as e:  # noqa: BLE001 -- a record never fails a run; the gate reports the missing hits
                print(f"ISOLATION (F339): hits not recorded: {e}", flush=True)


def pytest_load_initial_conftests(early_config, parser, args):
    """As early as pytest lets a plugin run (before conftests and test modules import): the process collector."""
    collector(targets())


def pytest_configure(config):
    files = targets()
    if files and not config.pluginmanager.has_plugin("bringup_isolation_tracer"):
        config.pluginmanager.register(Tracer(files, collector(files)), "bringup_isolation_tracer")
