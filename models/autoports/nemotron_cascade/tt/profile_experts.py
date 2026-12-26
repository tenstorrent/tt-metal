# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Timing only. Nonzero masks intentionally yield invalid data and run in isolation."""

import statistics
import time

import torch

import ttnn

from .layer import Weights, run, upload
from .model import host_tensor, load_layer


def probe(mesh, layer, source, length):
    x = source
    if length > 128:
        x = torch.cat(
            [source] + [source[torch.randperm(128)] + source.std() * torch.randn_like(source) * 0.12 for _ in range(7)]
        )
    inputs = upload(mesh, x, dtype=ttnn.float32)
    out = upload(mesh, torch.zeros((4, length, 2688)), True)
    timings = ttnn.to_device(host_tensor(mesh, torch.zeros((100, 32), dtype=torch.int32)), mesh)

    def step(mask):
        run(mesh, 32, x=inputs, output=out, prompt_groups=True, timing=timings, ablation=mask, **layer)

    def read():
        return torch.stack([ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(out)])

    step(None)
    correct = read()
    steps = 12 if length == 128 else 4
    masks = (0, 16, 32, 1, 2, 4, 8, 3, 7, 15)
    if length == 1024:
        masks += (64, 128, 1 | 64, 1 | 128, 9, 10, 12)
    for mask in masks:
        step(mask)
        ttnn.synchronize_device(mesh)
        if not mask:
            torch.testing.assert_close(read(), correct, atol=0, rtol=0)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            step(mask)
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(steps):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            samples.append((time.perf_counter() - start) * 1e3 / steps)
        ttnn.release_trace(mesh, trace)
        ts = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(timings)])
        cyc = [int(((ts[:, :84, i] - ts[:, :84, i - 1]) % 2**32).median()) for i in range(1, 6)]
        print(
            "prompt ablation",
            length,
            mask,
            "ms",
            round(statistics.median(samples), 4),
            "count",
            ts[0, 0, 20].item(),
            "cycles",
            cyc,
            "wave cycles",
            ts[:, :84, 25:30].flatten(0, 1).median(dim=0).values.tolist() if length == 1024 else [],
            flush=True,
        )
    step(None)
    torch.testing.assert_close(read(), correct, atol=0, rtol=0)


if __name__ == "__main__":
    torch.manual_seed(1729)
    torch.set_num_threads(4)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)["hidden"][1]
        layer = load_layer(dev, Weights(), 1, "E", 16)
        for length in (128, 1024):
            probe(dev, layer, data, length)
    finally:
        ttnn.close_mesh_device(dev)
