# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Scratch diagnostic only. Use the same fixture and read back both results after each group."""

import json
import time

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.timing import free, time_untraced
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.v4.test_mhc_measure import handoff  # noqa: F401
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

pytestmark = pytest.mark.use_module_device


def test_dispatch(device, handoff, request, capsys):
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    step, _ = handoff
    sync = lambda: ttnn.synchronize_device(device)
    _, out = time_untraced(step, sync)
    expected = [ttnn.to_torch(t) for t in out]
    free(out)

    def check(output):
        for name, ref, t in zip(("streams", "carry"), expected, output, strict=True):
            assert_equal(ref, ttnn.to_torch(t), name=name)

    def group(mode, launch):
        sync()
        samples = []
        result = None
        for _ in range(10):
            free(result)
            start = time.perf_counter_ns()
            cpu = time.thread_time_ns()
            result = launch()
            active = time.thread_time_ns() - cpu
            mid = time.perf_counter_ns()
            sync()
            end = time.perf_counter_ns()
            samples.append([mid - start, active, end - mid, end - start])
        if result is not None:
            check(result)
            free(result)
        with capsys.disabled():
            print("PROBE", mode, json.dumps(samples), flush=True)

    group("idle", lambda: None)
    for mode in "ETTE":
        if mode == "E":
            group(mode, step)
        else:
            with TracedStep(device, step) as traced:
                traced.capture()
                assert len(traced.controller._program) == 1
                group(mode, lambda: traced.replay(sync=False))
                check(traced.output)


def test_short_profile(device, handoff, request):
    """Stay below the device profiler's event buffer capacity."""
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    step, _ = handoff
    for i in range(3):
        out = step()
        ttnn.synchronize_device(device)
        if i == 2:
            expected = [ttnn.to_torch(t) for t in out]
        free(out)
    with TracedStep(device, step) as traced:
        traced.capture()
        traced.replay()
        for name, ref, t in zip(("streams", "carry"), expected, traced.output, strict=True):
            assert_equal(ref, ttnn.to_torch(t), name=name)


def test_cpu_profile(device, handoff, request):
    import ctypes
    import os

    profiler = ctypes.CDLL(os.environ["MHC_LIBPROFILER"])
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    step, _ = handoff
    sync = lambda: ttnn.synchronize_device(device)
    _, out = time_untraced(step, sync)
    expected = [ttnn.to_torch(t) for t in out]
    assert profiler.ProfilerStart(os.fsencode(os.environ["MHC_PROFILE_PATH"]))
    try:
        for _ in range(600):
            free(out)
            out = step()
            sync()
    finally:
        profiler.ProfilerStop()
    for name, ref, t in zip(("streams", "carry"), expected, out, strict=True):
        assert_equal(ref, ttnn.to_torch(t), name=name)
    free(out)


def test_host_groups(device, handoff, request, capsys, monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.mhc import tt_mhc

    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    step, _ = handoff
    sync = lambda: ttnn.synchronize_device(device)
    _, out = time_untraced(step, sync)
    expected = [ttnn.to_torch(t) for t in out]
    columns, ternary = [], []

    def measure(fn, bucket):
        def timed(*args, **kwargs):
            start = time.perf_counter_ns()
            result = fn(*args, **kwargs)
            bucket.append(time.perf_counter_ns() - start)
            return result

        return timed

    monkeypatch.setattr(tt_mhc, "_cols", measure(tt_mhc._cols, columns))
    monkeypatch.setattr(ttnn, "addcmul", measure(ttnn.addcmul, ternary))
    samples = []
    for _ in range(20):
        free(out)
        columns.clear()
        ternary.clear()
        start = time.perf_counter_ns()
        out = step()
        mid = time.perf_counter_ns()
        sync()
        assert len(columns) == 3 and len(ternary) == 19
        samples.append([sum(columns), sum(ternary), mid - start, time.perf_counter_ns() - start])
    for name, ref, t in zip(("streams", "carry"), expected, out, strict=True):
        assert_equal(ref, ttnn.to_torch(t), name=name)
    free(out)
    with capsys.disabled():
        print("PROBE groups", json.dumps(samples), flush=True)
