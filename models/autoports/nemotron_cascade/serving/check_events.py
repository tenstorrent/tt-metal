# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Calibrate CQ0 host events around repeated real prompt expert traces."""

import statistics
from pathlib import Path
from time import perf_counter_ns

import torch

import ttnn

from ..tt.layer import Weights, run, upload
from ..tt.model import load_layer
from .step_timing import Recorder, prefill_intervals


def probe(mesh):
    layer = load_layer(mesh, Weights(), 1, "E", 16)
    reference = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
    x = upload(mesh, reference["hidden"][1], dtype=ttnn.float32)
    y = upload(mesh, torch.zeros(4, 128, 2688), True)

    def step():
        run(mesh, 32, x=x, output=y, prompt_groups=True, **layer)

    def outputs():
        return torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(y)])

    step()
    baseline = outputs()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(16):
            step()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    path = Path("step_timing.bin")
    recorder = Recorder(path, event_api=ttnn)
    try:
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        record_cost, ends = [], []
        for burst in [1, 8]:
            samples = {True: [], False: []}
            for i in range(8):
                for enabled in (True, False) if i % 2 else (False, True):
                    begin = perf_counter_ns()
                    if enabled:
                        recorder.mark(i, b"P")
                    for _ in range(burst):
                        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
                    before = perf_counter_ns()
                    if enabled:
                        recorder.finish_prefill(i, 1, 0, mesh)
                        record_cost.append((perf_counter_ns() - before) / 1000)
                    ttnn.synchronize_device(mesh)
                    end = perf_counter_ns()
                    samples[enabled].append((end - begin) / 1e6)
                    if enabled:
                        ends.append(end)
                torch.testing.assert_close(outputs(), baseline, rtol=0, atol=0)
            off, on = map(statistics.median, [samples[False], samples[True]])
            print(f"burst={burst} no marker ms={off:.4f} with marker ms={on:.4f} change ms={on-off:.4f}", flush=True)
    finally:
        recorder.close()
        ttnn.release_trace(mesh, trace)
    errors = [
        abs(measured - expected) / 1000 for (_, measured), expected in zip(prefill_intervals(path), ends, strict=True)
    ]
    for name, values in [("event submission", record_cost), ("event disagreement with blocking sync", errors)]:
        print(f"{name} us median={statistics.median(values):.3f} max={max(values):.3f}")
    assert len(ends) == 16
    print("All four output shards matched every uninstrumented and instrumented run")


if __name__ == "__main__":
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=32000000,
    )
    try:
        probe(dev)
    finally:
        ttnn.close_mesh_device(dev)
