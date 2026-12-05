# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F339 (OWNER 2026-12-05): which lines of the task's changed model code an isolation test executed.

A pytest plugin. The gate turns it on (core/isolation.env) with ``PYTEST_PLUGINS`` naming this module and
``BRINGUP_ISOLATION_TRACE`` the files to trace (absolute paths, os.pathsep-separated): a plain safe-runner process
reads both at its start; a batch process and the resident runner run each plan entry as its own pytest.main with the
entry's environment, which reads them again (testing/batch.run_plan, testing/resident.run_env).

Only the items of a test module that declares itself an isolation test are traced (module level):
    ISOLATION_TEST = True                         every test of the file
    ISOLATION_TEST = ("test_a", "test_b")         those tests only
Each such module's hits go to the unit's results as the metric ``isolation_reach_<file stem>`` (value: lines hit;
``hits`` {file: [line, ...]}, ``traced`` [file, ...], ``tests`` [node id, ...]), next to the test's own metrics.

The tracer: coverage (in python_env) limited to the traced files, started around each marked item only; without
coverage, a sys.settrace / threading.settrace line tracer on the same files. Threads started during an item are
traced; a thread that already existed (a long-lived pool) is not.
"""

from __future__ import annotations

import os
import sys
import threading

import pytest

TRACE_ENV = "BRINGUP_ISOLATION_TRACE"
METRIC = "isolation_reach_"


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


class _Lines:
    """Fallback tracer: line events of the traced files' frames only."""

    def __init__(self, files):
        self.files, self.seen, self.hits = set(files), {}, {}

    def _ours(self, name: str) -> bool:
        if name not in self.seen:
            self.seen[name] = os.path.realpath(name) in self.files
        return self.seen[name]

    def _call(self, frame, event, arg):
        return self._line if event == "call" and self._ours(frame.f_code.co_filename) else None

    def _line(self, frame, event, arg):
        if event == "line":
            self.hits.setdefault(os.path.realpath(frame.f_code.co_filename), set()).add(frame.f_lineno)
        return self._line

    def start(self):
        threading.settrace(self._call)
        sys.settrace(self._call)

    def stop(self):
        sys.settrace(None)
        threading.settrace(None)

    def lines(self) -> dict:
        return self.hits


class _Coverage:
    def __init__(self, files):
        import coverage

        self.cov = coverage.Coverage(data_file=None, include=sorted(files), config_file=False)
        self.cov.set_option("run:disable_warnings", ["no-data-collected", "module-not-measured", "module-not-imported"])

    def start(self):
        self.cov.start()

    def stop(self):
        self.cov.stop()

    def lines(self) -> dict:
        d = self.cov.get_data()
        return {os.path.realpath(f): set(d.lines(f) or ()) for f in d.measured_files()}


def tracer(files):
    try:
        return _Coverage(files)
    except ImportError:
        return _Lines(files)


class Tracer:
    """One per pytest session: a tracer per marked module, started around each of its marked items."""

    def __init__(self, files: dict):
        self.files = files
        self.by_module: dict = {}  # module file -> (tracer, [node ids])

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        mod = getattr(item, "module", None)
        if mod is None or not marked(mod, getattr(item, "originalname", None) or item.name):
            return (yield)
        t, ids = self.by_module.setdefault(str(getattr(mod, "__file__", item.path)), (tracer(self.files), []))
        ids.append(item.nodeid)
        t.start()
        try:
            return (yield)
        finally:
            t.stop()

    def pytest_sessionfinish(self, session):
        from models.demos.common.bringup.core import metrics

        for path, (t, ids) in self.by_module.items():
            hits = {self.files[f]: sorted(v) for f, v in t.lines().items() if f in self.files and v}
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


def pytest_configure(config):
    files = targets()
    if files and not config.pluginmanager.has_plugin("bringup_isolation_tracer"):
        config.pluginmanager.register(Tracer(files), "bringup_isolation_tracer")
