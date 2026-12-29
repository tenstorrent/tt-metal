# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prefill traces that can span sub-device manager changes during a model forward."""

import time
from functools import partial

import ttnn
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from tt_py_test_utils_common.measure import trace

TracedStep = partial(trace.TracedStep, controller_factory=SubDeviceTraceController)
measure_host = partial(trace.measure_host, controller_factory=SubDeviceTraceController)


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
