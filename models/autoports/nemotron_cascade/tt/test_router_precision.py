# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate the loss from rounding the router input on actual adapter rows."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

import ttnn

from .layer import Weights, run, upload
from .model import host_tensor, load_layer


def compare(mesh, x, layer, index, ids, baseline, n):
    # The same rows must give the same TP partials with different batching.
    prompt = n >= 128
    union = n == 16
    shape = max(n, 32)
    source = upload(mesh, x[:shape], dtype=ttnn.float32)
    target = upload(mesh, torch.zeros(4, shape, 2688), True)
    record = ttnn.to_device(host_tensor(mesh, torch.full((shape, 16), -1, dtype=torch.int32)), mesh)

    def step(write=False):
        run(
            mesh,
            32 if prompt else n,
            x=source,
            output=target,
            routes=record if write else None,
            prompt_groups=prompt,
            packed_rank=True,
            route_union=union,
            **layer,
        )

    def result():
        return torch.stack([ttnn.to_torch(t).reshape(shape, 2688)[:n] for t in ttnn.get_device_tensors(target)])

    def call(lo, log=False):
        os.environ["CASCADE_ROUTER_LO"] = str(lo)
        step(log)

    print("Checking", index, n, flush=True)
    output = []
    for lo in range(2):
        call(lo, True)
        routes = torch.stack(
            [ttnn.to_torch(t).view(shape, 16)[:n, :6].sort(1).values for t in ttnn.get_device_tensors(record)]
        )
        assert routes.min() >= 0 and routes.max() < 128
        assert torch.equal(routes, routes[:1].expand_as(routes))
        output.append((routes[0], result()))
        call(lo)
        torch.testing.assert_close(output[-1][1], result(), rtol=0, atol=0)
    times = [[], []]
    traces = []
    try:
        for lo in range(2):
            tr = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                call(lo)
            finally:
                ttnn.end_trace_capture(mesh, tr, cq_id=0)
            traces.append(tr)
        reps = 5 if n > 1 else 24
        for r in range(7):
            for lo in (r % 2, 1 - r % 2):
                t = time.perf_counter()
                for _ in range(reps):
                    ttnn.execute_trace(mesh, traces[lo], cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                times[lo].append((time.perf_counter() - t) * 1e6 / reps)
                torch.testing.assert_close(output[lo][1], result(), rtol=0, atol=0)
    finally:
        for tr in traces:
            ttnn.release_trace(mesh, tr)
    print(
        json.dumps(
            dict(
                layer=index,
                n=n,
                errors=[int((a != ids[:n]).any(1).sum()) for a, _ in output],
                bf16_errors=int((baseline[:n] != ids[:n]).any(1).sum()),
                us=[statistics.median(a) for a in times],
            )
        ),
        flush=True,
    )
    return output


def check(mesh, weights, source, index):
    x = torch.load(source / f"residual-{index-1}.pt", weights_only=True, mmap=True)[-1024:]
    assert x.shape == (1024, 2688) and x.dtype == torch.float32
    gain, state = weights.layer(index)
    norm = torch.nn.functional.rms_norm(x, (2688,), gain.float(), 1e-5)

    def classify(z):
        scores = (z @ state["gate.weight"].float().T).sigmoid() + state["gate.e_score_correction_bias"].float()
        return scores.topk(6).indices.sort(1).values

    ids, baseline = classify(norm), classify(norm.bfloat16().float())
    # Put any disagreements first to exercise the same low-margin rows
    # at batch 1 and 16 as at the two full prompt lengths.
    perm = (ids != baseline).any(1).int().argsort(descending=True, stable=True)
    layer = load_layer(mesh, weights, index, "E", 16)
    ref = None
    for n in (1024, 128, 16, 1):
        out = compare(mesh, x[perm], layer, index, ids[perm], baseline[perm], n)
        if ref is None:
            ref = out
        else:
            for (a, b), (c, d) in zip(out, ref, strict=True):
                torch.testing.assert_close(a, c[:n], atol=0, rtol=0)
                torch.testing.assert_close(b, d[:, :n], atol=0, rtol=0)
    print("Exact cross-batch assignments and partials", index, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[38, 47])
    args = p.parse_args()
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        w = Weights()
        for i in args.layers:
            check(dev, w, args.capture, i)
    finally:
        ttnn.close_mesh_device(dev)
