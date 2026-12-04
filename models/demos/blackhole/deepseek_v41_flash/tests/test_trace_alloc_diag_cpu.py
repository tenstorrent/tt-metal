# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""trace_alloc_diag.install (DSV41_TRACE_ALLOC_LOG=1) with the measurement switches DSV41_TRACE_ALLOC_NOGC / DSV41_TRACE_ALLOC_OFF_FILE (sched 12-04, g4f2:
ttnn's verify_before_replay runs gc.collect() + a referrer report before every replay of a trace with a live post-capture buffer). A fake tracker module, no device."""
import importlib
import sys
import types

import pytest

MOD = "models.demos.blackhole.deepseek_v41_flash.tt.trace_alloc_diag"


@pytest.fixture
def fake(monkeypatch):
    calls = {"orig": 0, "query": 0}
    live = {7: {101: "program_cache: GenericOpDeviceOperation program_kind=0", 102: "ttnn.allocate_tensor_on_device"}}

    class Tracker:
        @staticmethod
        def verify_before_replay(mesh_device, trace_id):
            calls["orig"] += 1  # (the real one: gc.collect() + a referrer report, then raises)
            ids = live.get(trace_id, {})
            if ids:
                raise RuntimeError("Found %d device buffer(s) still alive before trace replay.\n" % len(ids) + "".join(f"Buffer {b} [op: {c}]\n" for b, c in ids.items()))

    def query(mesh_device, trace_id):
        calls["query"] += 1
        return dict(live.get(trace_id, {}))

    tracker = types.ModuleType("ttnn.tools.trace_allocation_tracker")
    tracker.TraceAllocationTracker = Tracker
    tracker.get_unsafe_tracked_ids = query
    tools = types.ModuleType("ttnn.tools")
    tools.trace_allocation_tracker = tracker
    ttnn = sys.modules.get("ttnn") or types.ModuleType("ttnn")
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setitem(sys.modules, "ttnn.tools", tools)
    monkeypatch.setitem(sys.modules, "ttnn.tools.trace_allocation_tracker", tracker)
    monkeypatch.setenv("DSV41_TRACE_ALLOC_LOG", "1")
    for k in ("DSV41_TRACE_ALLOC_NOGC", "DSV41_TRACE_ALLOC_OFF_FILE"):
        monkeypatch.delenv(k, raising=False)
    D = importlib.reload(importlib.import_module(MOD))
    D._SEEN.clear()
    return D, Tracker, calls


def test_default_path_wraps_the_raise_into_a_log(fake, capsys):
    D, T, calls = fake
    D.install()
    for _ in range(3):
        assert T.verify_before_replay(None, 7) is None
    assert calls["orig"] == 3 and calls["query"] == 0  # (the original check, gc and all, at every replay)
    out = capsys.readouterr().out
    assert out.count("TRACE-ALLOC-DIAG trace 7: 2 buffers alive before replay") == 1


def test_nogc_queries_once_per_replay_and_logs_the_same_format(fake, capsys, monkeypatch):
    D, T, calls = fake
    monkeypatch.setenv("DSV41_TRACE_ALLOC_NOGC", "1")
    D.install()
    for _ in range(5):
        assert T.verify_before_replay(None, 7) is None
    assert T.verify_before_replay(None, 3) is None  # (a trace without post-capture buffers)
    assert calls["orig"] == 0 and calls["query"] == 6  # (no gc.collect / referrer report: the original is never called)
    out = capsys.readouterr().out
    assert out.count("TRACE-ALLOC-DIAG trace 7: 2 buffers alive before replay (allocated after its capture)") == 1
    assert "TRACE-ALLOC-DIAG   x1 program_cache: GenericOpDeviceOperation program_kind=0" in out  # (trackgate's rule (b) still sees it)
    assert "TRACE-ALLOC-DIAG   x1 ttnn.allocate_tensor_on_device" in out


def test_off_file_latches_the_check_off(fake, capsys, monkeypatch, tmp_path):
    D, T, calls = fake
    off = tmp_path / "off"
    monkeypatch.setenv("DSV41_TRACE_ALLOC_NOGC", "1")
    monkeypatch.setenv("DSV41_TRACE_ALLOC_OFF_FILE", str(off))
    D.install()
    T.verify_before_replay(None, 3)
    assert calls["query"] == 1
    off.write_text("")
    for _ in range(40):
        T.verify_before_replay(None, 7)
    q = calls["query"]
    assert q <= 1 + 16  # (the file is looked at every 16 replays)
    off.unlink()
    for _ in range(40):
        T.verify_before_replay(None, 7)
    assert calls["query"] == q and calls["orig"] == 0  # (latched off for the rest of the process)
    assert "TRACE-ALLOC-DIAG off:" in capsys.readouterr().out
