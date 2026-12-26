# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Probe grouped expert programs with TP reduction and residual on the same workers."""

import argparse
import statistics
import time

import torch

import ttnn

from .collective import Collective, CollectivePool
from .layer import Weights, run, upload
from .model import host_tensor, load_layer
from .prompt_projection import post
from .sampler import Sampler


def probe(mesh, ring, layer, x, index, share):
    rows = len(x)
    inp = upload(mesh, x, dtype=ttnn.float32)
    tmp = upload(mesh, torch.zeros(4, rows, 2688), True)
    out = [upload(mesh, torch.zeros_like(x), dtype=ttnn.float32) for _ in range(2)]
    stamps = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)

    def step(fused, measure=False):
        run(
            mesh,
            32,
            x=inp,
            output=out[fused] if fused else tmp,
            prompt_groups=True,
            share_up=share if fused else 0,
            prompt_tp=ring if fused else None,
            timing=stamps if measure else None,
            **layer,
        )
        if not fused:
            post(mesh, inp, tmp, None, out[0], ring)

    def check():
        for result in out:
            for t in ttnn.get_device_tensors(result):
                torch.testing.assert_close(ttnn.to_torch(t).view_as(expected), expected, atol=0, rtol=0)

    print("warm", index, rows, "share", share, flush=True)
    step(False)
    expected = ttnn.to_torch(ttnn.get_device_tensors(out[0])[0]).clone()
    assert torch.isfinite(expected).all() and expected.abs().sum() > 0
    step(True, True)
    check()
    ts = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(stamps)])
    print("output cycles", ((ts[:, :84, 5] - ts[:, :84, 4]) % 2**32).median().item(), flush=True)
    step(True)
    check()
    traces = []
    try:
        for fused in (False, True):
            ttnn.synchronize_device(mesh)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                step(fused)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            traces.append(trace)
        times = [[], []]
        for i in range(8):
            for k in (i % 2, 1 - i % 2):
                start = time.perf_counter()
                for _ in range(4):
                    ttnn.execute_trace(mesh, traces[k], cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                times[k].append((time.perf_counter() - start) * 250)
            check()
        print("expert TP", index, rows, "ms", *[round(statistics.median(t[1:]), 5) for t in times], flush=True)
    finally:
        for t in traces:
            ttnn.release_trace(mesh, t)


def test(mesh, options):
    pool = CollectivePool(mesh, prompt_pairs=True)
    ring = Collective(mesh, 32, pool)
    sampler = Sampler(mesh)
    print("L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    weights = Weights()
    data = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)
    for index in options.layers:
        layer = load_layer(mesh, weights, index, "E", 16)
        block = data["hidden"][index].float().view(128, 2688)
        for n in options.lengths:
            x = block.repeat(n // 128, 1)
            if n > 128:
                x[128:] += torch.randn_like(x[128:]) * block.std() * 0.12
            probe(mesh, ring, layer, x, index, 0)
            if n > 128 and options.compare_share:
                probe(mesh, ring, layer, x, index, 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 1024, 256, 512])
    parser.add_argument("--compare-share", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1729)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        test(dev, options)
    finally:
        ttnn.close_mesh_device(dev)
