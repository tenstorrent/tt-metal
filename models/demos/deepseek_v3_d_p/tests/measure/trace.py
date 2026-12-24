# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A traced step through SubDeviceTraceController, which also captures models that load sub-device managers
mid-forward. capture(): attach the controller, run `compile_runs` untimed calls, then capture one call into `output`.
Allocate anything a replay writes into before capture(): a buffer allocated while the trace is live can land on its
scratch. Leaving the `with` ends an open capture, syncs, releases and frees `output`; a
cleanup error never replaces the error in flight."""

import time
from contextlib import contextmanager

from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.timing import free, time_untraced
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController


@contextmanager
def recorded_call(mesh, fn, *args):
    """Record one call on queue zero and own its trace until the replay checks finish."""
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        try:
            output = fn(*args)
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        yield trace, output
    finally:
        ttnn.release_trace(mesh, trace)


def drain(mesh_device) -> None:
    """Best-effort sync before freeing; never raises."""
    try:
        ttnn.synchronize_device(mesh_device)
    except Exception as e:
        logger.debug(f"drain before cleanup failed: {e}")


class TracedStep:
    def __init__(self, mesh_device, step, *, attach=None, detach=None, compile_runs=1):
        self.mesh_device, self.step, self.compile_runs = mesh_device, step, compile_runs
        self._attach, self._detach = attach, detach
        self.controller = SubDeviceTraceController(mesh_device)
        self.output, self._capturing = None, False

    def __enter__(self):
        return self

    def capture(self):
        if self._attach is not None:
            self._attach(self.controller)
        for _ in range(self.compile_runs):
            free(self.step())
        ttnn.synchronize_device(self.mesh_device)
        self._capturing = True
        self.controller.begin_capture()
        self.output = self.step()
        self.controller.end_capture()
        self._capturing = False
        return self

    def replay(self, sync=True):
        self.controller.replay(sync=sync)

    def __exit__(self, exc_type, exc, tb):
        errors = []
        if self._capturing:
            try:
                self.controller.end_capture()
                self._capturing = False
            except Exception as e:  # still capturing: release() would raise, so skip it
                logger.warning(f"ending the failed capture failed: {e}")
        cleanup = [self._detach, lambda: free(self.output)]
        if not self._capturing:
            drain(self.mesh_device)
            cleanup.insert(0, self.controller.release)
        for fn in cleanup:
            try:
                if fn is not None:
                    fn()
            except Exception as e:
                logger.warning(f"trace cleanup failed: {e}")
                errors.append(e)
        self.output = None
        if errors and exc is None:
            raise errors[0]
        return False


def time_traced(traced):
    """Host ms of one replay through a sync (no warm-up replay), as a one-sample list."""
    ttnn.synchronize_device(traced.mesh_device)
    t0 = time.perf_counter()
    traced.replay()
    return [(time.perf_counter() - t0) * 1e3]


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


def measure_host(mesh_device, step, *, attach=None, detach=None, check_output=None):
    """Untraced and traced host ms of `step` (time_untraced, then one replay) and the minimum per-device PCC of the
    traced output against the last timed eager output. An optional per-chip assertion runs before PCC."""
    from models.common.utility_functions import comp_pcc

    def per_device(t):
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(ttnn.from_device(t))]

    untraced, out = time_untraced(step, lambda: ttnn.synchronize_device(mesh_device))
    try:
        eager = per_device(out)
    finally:
        ttnn.deallocate(out)
    with TracedStep(mesh_device, step, attach=attach, detach=detach) as traced:
        traced.capture()
        traced_ms = time_traced(traced)
        replayed = per_device(traced.output)
    if check_output is not None:
        for chip, (expected, actual) in enumerate(zip(eager, replayed, strict=True)):
            check_output(expected, actual, name=f"traced vs eager on chip {chip}")
    return untraced, traced_ms, min(comp_pcc(a, b)[1] for a, b in zip(eager, replayed, strict=True))
