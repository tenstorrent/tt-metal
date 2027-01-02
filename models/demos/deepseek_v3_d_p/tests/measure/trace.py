# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prefill traces that can span sub-device manager changes during a model forward."""

import time
from functools import partial
from statistics import median

import torch

import ttnn
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from tt_py_test_utils_common.measure import trace
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged

TracedStep = partial(trace.TracedStep, controller_factory=SubDeviceTraceController)
measure_host = partial(trace.measure_host, controller_factory=SubDeviceTraceController)


def assert_l1_invariant(mesh, run, expected, *, warm_layout=False):
    """Check exact outputs and program reuse with 64 KiB less free L1 per core."""

    grid = mesh.compute_with_storage_grid_size()
    programs = mesh.num_program_cache_entries()
    extra = ttnn.empty(
        (1, 1, grid.x * grid.y * 32, 1024),
        device=mesh,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    try:
        if warm_layout:
            # Adaptive ops may specialize once for this artificial memory layout.
            torch.testing.assert_close(run(), expected, rtol=0, atol=0)
            programs = mesh.num_program_cache_entries()
        torch.testing.assert_close(run(), expected, rtol=0, atol=0)
        assert mesh.num_program_cache_entries() == programs
    finally:
        ttnn.deallocate(extra)
    if warm_layout:
        torch.testing.assert_close(run(), expected, rtol=0, atol=0)
        assert mesh.num_program_cache_entries() == programs


def device_samples_us(mesh_device, step, samples=7):
    """Sum each program's slowest chip after two untimed calls. The step returns an owned tensor."""

    def run():
        ttnn.deallocate(step())

    run()
    run()
    ttnn.synchronize_device(mesh_device)
    times = []
    for _ in range(samples):
        _, programs = profile_realtime_program_merged(mesh_device, run)
        assert programs, "No program durations reported"
        times.append(sum(p["duration_ns"] for p in programs.values()) / 1e3)
    return times


def segmented_traced_us(mesh_device, fn, n=20):
    """Mean host time in microseconds over back-to-back segmented replays of fn(controller)."""

    def capture_step():
        # Dispatch may return a borrowed buffer. Keep it out of TracedStep's output cleanup.
        fn(controller)

    with TracedStep(mesh_device, capture_step, compile_runs=0) as traced:
        controller = traced.controller
        fn(None)  # Compile eagerly before attaching a controller to the captured call.
        traced.capture()
        controller.replay()
        t0 = time.perf_counter()
        for _ in range(n):
            controller.replay(sync=False)
        ttnn.synchronize_device(mesh_device)
        return (time.perf_counter() - t0) / n * 1e6


def measure_replays(mesh, step, *, reset=None, state_digest=None, controller=None, profile_ops=None, observe=None):
    """Check a sharded [SP, TP] result, then sample one trace 15 times with a host sync per replay.

    Reset mutable state before the eager reference and the final checked replay, outside the clock.
    An observer can collect extra device data during the first call only.
    For multi-op blocks, collect per-op nanoseconds under the same clock policy as the trace.
    """
    from contextlib import nullcontext

    from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3))

    def read(t):
        return ttnn.to_torch(t, mesh_composer=composer).float().flatten(0, -2)

    def exact(a, b, *, name):
        torch.testing.assert_close(a, b, atol=0, rtol=0, msg=name)

    if reset:
        reset()
    with observe if observe is not None else nullcontext():
        out = step()
    ttnn.synchronize_device(mesh)
    reference = read(out)
    ttnn.deallocate(out)
    assert torch.isfinite(reference).all() and torch.count_nonzero(reference)
    state = state_digest() if state_digest else None
    samples = []

    def sample(traced):
        traced.replay()
        samples.extend(trace.time_traced(traced)[0] for _ in range(15))
        if reset:
            reset()
            traced.replay()
        exact(reference, read(traced.output), name="last replay against original eager output")

    clock = hold_full_cpu_clock()
    try:
        attach = {} if controller is None else dict(attach=controller, detach=lambda: controller(None))
        eager, traced, pcc = measure_host(
            mesh, step, check_output=None if reset else exact, after_replay=sample, **attach
        )
        if state_digest:
            assert state_digest() == state, "State changed between the eager call and replay"
        times = dict(
            eager_ms=eager, traced_ms=traced, replay_ms=samples, trace_median_ms=median(samples), replay_pcc=pcc
        )
        if profile_ops is None:
            times["device_us"] = device_samples_us(mesh, step)
        else:
            times["op_ns"] = profile_ops()
        return reference, times
    finally:
        clock.restore()
