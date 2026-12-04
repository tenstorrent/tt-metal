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
                raise RuntimeError(
                    "Found %d device buffer(s) still alive before trace replay.\n" % len(ids)
                    + "".join(f"Buffer {b} [op: {c}]\n" for b, c in ids.items())
                )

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
    assert (
        "TRACE-ALLOC-DIAG   x1 program_cache: GenericOpDeviceOperation program_kind=0" in out
    )  # (trackgate's rule (b) still sees it)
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


def _registry(monkeypatch, entries):
    import importlib as _il

    pkg = _il.import_module("models.demos.blackhole.deepseek_v41_flash.tt")
    pv = types.ModuleType("models.demos.blackhole.deepseek_v41_flash.tt.p_views")
    pv.rebuild_trace_kept = lambda: entries
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.deepseek_v41_flash.tt.p_views", pv)
    monkeypatch.setattr(pkg, "p_views", pv, raising=False)


def test_exempt_store_registry_nogc(fake, capsys, monkeypatch):
    """DSV41_TRACE_ALLOC_EXEMPT=store (coordinator 12-04, rel8 gate): store's rebuild-trace kept buffers (registry uid) are logged apart, not counted"""
    D, T, calls = fake
    monkeypatch.setenv("DSV41_TRACE_ALLOC_NOGC", "1")
    monkeypatch.setenv("DSV41_TRACE_ALLOC_EXEMPT", "store")
    _registry(monkeypatch, {"7": [{"uid": 102, "addr": 4096, "bytes": 1310720}]})
    D.install()
    assert T.verify_before_replay(None, 7) is None
    out = capsys.readouterr().out
    assert "TRACE-ALLOC-EXEMPT trace 7: 1 store rebuild-trace kept buffer(s) (registry), not counted" in out
    assert (
        "TRACE-ALLOC-DIAG trace 7: 1 buffers alive before replay (allocated after its capture)" in out
    )  # (101 still counts)
    assert "TRACE-ALLOC-DIAG   x1 program_cache: GenericOpDeviceOperation program_kind=0" in out
    assert "x1 ttnn.allocate_tensor_on_device" not in out


def test_exempt_all_or_no_uid(fake, capsys, monkeypatch):
    D, T, calls = fake
    monkeypatch.setenv("DSV41_TRACE_ALLOC_NOGC", "1")
    monkeypatch.setenv("DSV41_TRACE_ALLOC_EXEMPT", "store")
    _registry(monkeypatch, {"7": [{"uid": 101}, {"uid": 102}]})
    D.install()
    assert T.verify_before_replay(None, 7) is None
    out = capsys.readouterr().out
    assert (
        "TRACE-ALLOC-EXEMPT trace 7: 2 store rebuild-trace kept buffer(s)" in out
        and "TRACE-ALLOC-DIAG trace 7" not in out
    )
    _registry(monkeypatch, {"7": [{"addr": 4096, "bytes": 64}]})  # (no uid: nothing exempt, said once)
    D._SEEN.clear()
    assert T.verify_before_replay(None, 7) is None
    out = capsys.readouterr().out
    assert "registry has 1 entries but no 'uid': nothing is exempt" in out
    assert "TRACE-ALLOC-DIAG trace 7: 2 buffers alive before replay" in out


def test_exempt_off_by_default(fake, capsys, monkeypatch):
    D, T, calls = fake
    _registry(monkeypatch, {"MeshTraceId(149)": [{"uid": 102}]})
    D.install()  # (no DSV41_TRACE_ALLOC_EXEMPT: the registry is not read)
    T.verify_before_replay(None, 7)
    out = capsys.readouterr().out
    assert "TRACE-ALLOC-EXEMPT" not in out and "TRACE-ALLOC-DIAG trace 7: 2 buffers alive" in out


def test_exempt_default_path(fake, capsys, monkeypatch):
    """the default (gc + raise) path: the raised message's exempt buffer is dropped, the rest logged as before"""
    D, T, calls = fake
    monkeypatch.setenv("DSV41_TRACE_ALLOC_EXEMPT", "store")
    _registry(monkeypatch, {"7": [{"uid": 102}]})
    D.install()
    T.verify_before_replay(None, 7)
    out = capsys.readouterr().out
    assert calls["orig"] == 1
    assert "TRACE-ALLOC-EXEMPT trace 7: 1 store rebuild-trace kept buffer(s)" in out
    assert "TRACE-ALLOC-DIAG trace 7: 1 buffers alive before replay" in out
    assert (
        "x1 program_cache: GenericOpDeviceOperation program_kind=0" in out
        and "ttnn.allocate_tensor_on_device" not in out
    )


def test_exempt_only_at_store_traces(fake, capsys, monkeypatch):
    """store's rule: a registry buffer flagged at a trace that is NOT a store rebuild trace still counts"""
    D, T, calls = fake
    monkeypatch.setenv("DSV41_TRACE_ALLOC_NOGC", "1")
    monkeypatch.setenv("DSV41_TRACE_ALLOC_EXEMPT", "store")
    _registry(monkeypatch, {"MeshTraceId(149)": [{"uid": 102}]})  # (trace 7 is not a store trace)
    D.install()
    assert T.verify_before_replay(None, 7) is None
    out = capsys.readouterr().out
    assert "TRACE-ALLOC-EXEMPT" not in out and "TRACE-ALLOC-DIAG trace 7: 2 buffers alive before replay" in out
