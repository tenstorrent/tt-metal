# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure full K windows on a mixed batch, checking the partial on every rank."""

import statistics
import time

import torch

import ttnn

from .layer import Weights, run, upload
from .model import load_layer


def benchmark(mesh, layer, source, batch, valid):
    x = torch.zeros((32, 2688))
    x[:valid] = source[:valid]
    inputs = upload(mesh, x, dtype=ttnn.float32)
    out = upload(mesh, torch.zeros((4, 32, 2688)), True)

    def step(wave):
        split, protocol, trim = wave
        run(
            mesh,
            batch,
            x=inputs,
            output=out,
            route_union=True,
            union_wave=protocol,
            split=split,
            trim_union=trim,
            **layer,
        )

    def read():
        return torch.stack([ttnn.to_torch(t).view(32, -1)[:batch].clone() for t in ttnn.get_device_tensors(out)])

    control = (1, 2, False)
    for wave in (control, (1, 2, True), (4, 2, True), (4, 3, True)):
        step(wave)
        result = read()
        assert result.isfinite().all()
        if wave != control:
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
        else:
            reference = result
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            step(wave)
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(12):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            samples.append((time.perf_counter() - start) * 1e6 / 12)
        ttnn.release_trace(mesh, trace)
        torch.testing.assert_close(read(), reference, rtol=0, atol=0)
        print("B", batch, "valid", valid, "split", wave, "us", round(statistics.median(samples), 3), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        hidden = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)["hidden"]
        weights = Weights()
        for index in (1, 22):
            layer = load_layer(dev, weights, index, "E", 16)
            print("layer", index, flush=True)
            for batch, valid in ((16, 16), (16, 5), (16, 0), (32, 32)):
                benchmark(dev, layer, hidden[index, ::4], batch, valid)
    finally:
        ttnn.close_mesh_device(dev)
