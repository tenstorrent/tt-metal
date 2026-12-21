# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin for profiled passes of long model tests (used by tests/scripts/run_op_profile.sh).

The device profiler keeps a fixed number of programs per device between reads, and the e2e demos
never read it. Two switches make such a test fit, without editing the test:

OP_PROFILE_FLUSH_EVERY=<n>
    Read the device profiler after every <n> ttnn op calls and after every trace replay, so the
    buffer never fills. A read happens only between ops and never while a trace is being captured.
    One Python op call can dispatch several device programs, so keep <n> well below the
    op-support-count of the pass.

OP_PROFILE_MAX_REPLAYS=<k>
    Stop the test before the (k+1)-th replay of any one trace. Every replay of a trace dispatches the
    same programs, so k replays are a complete profile of that phase. The test then fails with
    OpProfileStop. Teardown closes the device as usual and the profiler writes its report.

OP_PROFILE_COLLECT=<label>
    After each test, copy every per-op report found under generated/profiler/ to
    generated/op_profile/<label>/<test id>/. A test that profiles itself (run_device_perf) clears the
    profiler folder on its next run, so without this only the last report of a leg survives. Only the
    outermost pytest process collects; the profiled child process inherits the setting and ignores it.

All are off unless set. Nothing here changes what an op computes.
"""
import glob
import os
import re
import shutil

FLUSH_EVERY = int(os.environ.get("OP_PROFILE_FLUSH_EVERY", "0") or 0)
MAX_REPLAYS = int(os.environ.get("OP_PROFILE_MAX_REPLAYS", "0") or 0)
COLLECT = os.environ.get("OP_PROFILE_COLLECT", "")
_collected = set()


class OpProfileStop(RuntimeError):
    """Raised to end a profiled pass once enough trace replays were recorded."""


_state = {"device": None, "ops": 0, "capturing": 0, "replays": {}, "flushes": 0, "failed_flushes": 0}


def _flush(ttnn, reason):
    device = _state["device"]
    if device is None or _state["capturing"]:
        return
    try:
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        _state["flushes"] += 1
    except Exception as exc:  # noqa: BLE001  a failed read must not change the test's outcome
        _state["failed_flushes"] += 1
        print(f"[op-profile] profiler read failed ({reason}): {exc}", flush=True)
    _state["ops"] = 0


def _install(ttnn):
    from ttnn import decorators

    def remember(name):
        original = getattr(ttnn, name, None)
        if original is None:
            return

        def opened(*args, **kwargs):
            device = original(*args, **kwargs)
            _state["device"] = device
            return device

        setattr(ttnn, name, opened)

    def forget(name):
        original = getattr(ttnn, name, None)
        if original is None:
            return

        def closed(*args, **kwargs):
            _state["device"] = None
            return original(*args, **kwargs)

        setattr(ttnn, name, closed)

    for name in ("open_mesh_device", "open_device", "CreateDevice"):
        remember(name)
    for name in ("close_mesh_device", "close_device"):
        forget(name)

    begin_capture, end_capture = ttnn.begin_trace_capture, ttnn.end_trace_capture

    def begin_trace_capture(*args, **kwargs):
        _state["capturing"] += 1
        return begin_capture(*args, **kwargs)

    def end_trace_capture(*args, **kwargs):
        try:
            return end_capture(*args, **kwargs)
        finally:
            _state["capturing"] = max(0, _state["capturing"] - 1)

    ttnn.begin_trace_capture, ttnn.end_trace_capture = begin_trace_capture, end_trace_capture

    execute = ttnn.execute_trace

    def execute_trace(mesh_device, trace_id, *args, **kwargs):
        key = str(trace_id)
        done = _state["replays"].get(key, 0)
        if MAX_REPLAYS and done >= MAX_REPLAYS:
            raise OpProfileStop(f"trace {key} was replayed {done} times; OP_PROFILE_MAX_REPLAYS={MAX_REPLAYS}")
        if _state["device"] is None:
            _state["device"] = mesh_device
        result = execute(mesh_device, trace_id, *args, **kwargs)
        _state["replays"][key] = done + 1
        if FLUSH_EVERY:
            _flush(ttnn, "trace replay")
        return result

    ttnn.execute_trace = execute_trace

    if FLUSH_EVERY:
        call = decorators.FastOperation.__call__

        def counted_call(self, *args, **kwargs):
            result = call(self, *args, **kwargs)
            if not _state["capturing"]:
                _state["ops"] += 1
                if _state["ops"] >= FLUSH_EVERY:
                    _flush(ttnn, "op count")
            return result

        decorators.FastOperation.__call__ = counted_call


def _collect(nodeid):
    root = os.environ.get("TT_METAL_HOME") or os.getcwd()
    test = re.sub(r"[^A-Za-z0-9._-]+", "_", nodeid.split("::", 1)[-1])[:120]
    for path in sorted(
        glob.glob(os.path.join(root, "generated", "profiler", "**", "ops_perf_results_*.csv"), recursive=True)
    ):
        try:
            stat = os.stat(path)
        except OSError:
            continue
        key = (path, stat.st_mtime_ns, stat.st_size)
        if key in _collected:
            continue
        _collected.add(key)
        sub = os.path.relpath(os.path.dirname(path), os.path.join(root, "generated", "profiler")).split(os.sep)[0]
        dst = os.path.join(root, "generated", "op_profile", COLLECT, test)
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(path, os.path.join(dst, f"{sub}__{os.path.basename(path)}"))
        print(f"[op-profile] kept {os.path.relpath(path, root)} for {test}", flush=True)


def pytest_runtest_teardown(item, nextitem):
    if COLLECT and os.environ.get("OP_PROFILE_COLLECT_OWNER") == str(os.getpid()):
        try:
            _collect(item.nodeid)
        except Exception as exc:  # noqa: BLE001  collecting must not change the test's outcome
            print(f"[op-profile] could not keep the report: {exc}", flush=True)


def pytest_configure(config):
    if COLLECT and "OP_PROFILE_COLLECT_OWNER" not in os.environ:
        os.environ["OP_PROFILE_COLLECT_OWNER"] = str(os.getpid())
    if not (FLUSH_EVERY or MAX_REPLAYS):
        return
    import ttnn

    _install(ttnn)
    print(
        f"[op-profile] plugin active: flush every {FLUSH_EVERY} ops, at most {MAX_REPLAYS} replays per trace",
        flush=True,
    )


def pytest_unconfigure(config):
    if FLUSH_EVERY or MAX_REPLAYS:
        print(
            f"[op-profile] profiler reads: {_state['flushes']} (failed: {_state['failed_flushes']}), "
            f"replays per trace: {_state['replays']}",
            flush=True,
        )
