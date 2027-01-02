# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Capture one TTNN step for replay. A caller can supply its own trace controller.
capture(): attach the controller, run `compile_runs` untimed calls, then capture one call into `output`.
Allocate anything a replay writes into before capture(): a buffer allocated while the trace is live can land on its
scratch. Leaving the `with` ends an open capture, syncs, releases and frees `output`; a
cleanup error never replaces the error in flight."""

import time

from loguru import logger

import ttnn
from tt_py_test_utils_common.measure.timing import free, time_untraced


def drain(mesh_device) -> None:
    """Best-effort sync before freeing; never raises."""
    try:
        ttnn.synchronize_device(mesh_device)
    except Exception as e:
        logger.debug(f"drain before cleanup failed: {e}")


class _SingleTrace:
    """One TTNN trace on the default command queue."""

    def __init__(self, mesh_device):
        self.mesh_device = mesh_device
        self._trace_id = None
        self._open = False

    def begin_capture(self):
        self._trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        self._open = True

    def end_capture(self):
        if self._open:
            self._open = False  # Even a failed end registers the trace. Cleanup must not end it twice.
            ttnn.end_trace_capture(self.mesh_device, self._trace_id, cq_id=0)

    def replay(self, sync=True):
        ttnn.execute_trace(self.mesh_device, self._trace_id, cq_id=0, blocking=False)
        if sync:
            ttnn.synchronize_device(self.mesh_device)

    def release(self):
        if self._trace_id is not None:
            ttnn.release_trace(self.mesh_device, self._trace_id)
            self._trace_id = None


class TracedStep:
    def __init__(self, mesh_device, step, *, attach=None, detach=None, compile_runs=1, controller_factory=_SingleTrace):
        self.mesh_device, self.step, self.compile_runs = mesh_device, step, compile_runs
        self._attach, self._detach = attach, detach
        self.controller = controller_factory(mesh_device)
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


def measure_host(
    mesh_device,
    step,
    *,
    attach=None,
    detach=None,
    check_output=None,
    prepare=None,
    controller_factory=_SingleTrace,
    after_replay=None,
):
    """Untraced and traced host ms of `step` (time_untraced, then one replay) and the minimum per-device PCC of the
    traced output against the last timed eager output. An optional per-chip assertion runs before PCC.
    prepare restores mutable inputs outside each timed interval. It must reuse preallocated buffers during replay.
    after_replay(traced) can take additional samples on the live trace after the timed output has been copied."""
    from tt_py_test_utils_common.utility_functions import comp_pcc

    def per_device(t):
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(ttnn.from_device(t))]

    untraced, out = time_untraced(step, lambda: ttnn.synchronize_device(mesh_device), prepare=prepare)
    try:
        eager = per_device(out)
    finally:
        ttnn.deallocate(out)
    # A prepared step already compiled during warm-up. Capture with the same fresh inputs.
    with TracedStep(
        mesh_device,
        step,
        attach=attach,
        detach=detach,
        compile_runs=int(prepare is None),
        controller_factory=controller_factory,
    ) as traced:
        if prepare is not None:
            prepare()
        traced.capture()
        if prepare is not None:
            prepare()
        traced_ms = time_traced(traced)
        replayed = per_device(traced.output)
        if after_replay is not None:
            after_replay(traced)
    if check_output is not None:
        for chip, (expected, actual) in enumerate(zip(eager, replayed, strict=True)):
            check_output(expected, actual, name=f"traced vs eager on chip {chip}")
    return untraced, traced_ms, min(comp_pcc(a, b)[1] for a, b in zip(eager, replayed, strict=True))
