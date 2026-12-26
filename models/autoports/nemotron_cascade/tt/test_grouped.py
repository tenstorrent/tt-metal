# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP partials and in-kernel clocks for packed expert waves."""

import argparse
import statistics
import time

import torch

import ttnn

from .layer import Weights, run, upload
from .model import host_tensor, load_layer


def test(mesh, weights, data, index):
    x, y = data["hidden"][index : index + 2]
    a = load_layer(mesh, weights, index, "E", 16)
    inp = upload(mesh, x)
    output = upload(mesh, torch.zeros((4, 128, 2688)), True)
    timing = ttnn.to_device(host_tensor(mesh, torch.zeros((100, 32), dtype=torch.int32)), mesh)

    def step(clock=None):
        run(mesh, 32, x=inp, output=output, timing=clock, prompt_groups=True, **a)

    print("grouped", index, "launch", flush=True)
    step(timing)
    ts = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(timing)])
    print(
        "median cycles",
        [((ts[:, :84, k] - ts[:, :84, k - 1]) % 2**32).median().item() for k in range(1, 6)],
        flush=True,
    )
    result = sum(ttnn.to_torch(t).view(128, -1).float() for t in ttnn.get_device_tensors(output))
    gold = y - x
    errors = (result - gold).norm(dim=1) / gold.norm(dim=1)
    print(
        "branch median max",
        errors.median().item(),
        errors.max().item(),
        "global",
        float((result - gold).norm() / gold.norm()),
        flush=True,
    )
    # Compare the packed wave against four independent fixed-order unions.
    out = upload(mesh, torch.zeros(4, 32, 2688), True)
    for j, block in enumerate(x.split(32)):
        source = upload(mesh, block)
        run(mesh, 32, x=source, output=out, route_union=True, **a)
        for actual, ref in zip(ttnn.get_device_tensors(output), ttnn.get_device_tensors(out)):
            tiled = ttnn.to_torch(actual).view(128, -1)[32 * j : 32 * j + 32]
            target = ttnn.to_torch(ref).view(32, -1)
            torch.testing.assert_close(tiled, target, atol=0, rtol=0)
    step()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        step()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for i in range(20):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        samples.append((time.perf_counter() - start) * 50)
    ttnn.release_trace(mesh, trace)
    print("grouped layer ms", statistics.median(samples), samples, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, nargs="+", default=[1])
    options = p.parse_args()
    torch.set_num_threads(4)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        weights = Weights()
        data = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)
        for index in options.layers:
            test(dev, weights, data, index)
    finally:
        ttnn.close_mesh_device(dev)
