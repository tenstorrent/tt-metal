# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure fused compensated projections against FP32 on real residuals and paired TP."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import ttnn

from . import attention, attention_prefill, prompt_projection
from .collective import Collective, CollectivePool
from .layer import Weights, run, upload
from .max_attention import compare, load, query_rows
from .model import host_tensor, load_layer
from .sampler import Sampler


def download(t, width):
    return torch.stack([ttnn.to_torch(a).view(-1, width).clone() for a in ttnn.get_device_tensors(t)])


def timing(mesh, call, n):
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        call()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        reps = 4 if n >= 128 else 16
        times = []
        for _ in range(5):
            ttnn.synchronize_device(mesh)
            start = time.perf_counter()
            for _ in range(reps):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append(1e6 * (time.perf_counter() - start) / (2 * reps))
        return statistics.median(times)
    finally:
        ttnn.release_trace(mesh, trace)


def cpu(x, w, i):
    g, state = w.layer(i)
    norm = F.rms_norm(x, (2688,), g.float(), 1e-5)

    def linear(y, letter):
        return F.linear(y, state[f"{letter}_proj.weight"].float())

    q = linear(norm, "q").view(len(x), 32, 128)
    k, v = [linear(norm, a).view(len(x), 2, 128) for a in "kv"]
    mixed = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True, enable_gqa=True
    )
    mixed = mixed.transpose(0, 1).reshape(len(x), -1)
    return dict(q=q, k=k, v=v, mixed=mixed, y=x + linear(mixed, "o"))


def measure(mesh, pool, layer, x, ref, index, n, mode, seed, timed):
    os.environ["CASCADE_WIDE_ATTENTION"] = str(mode)
    b = min(n, 32)
    r = max(n, 32)
    ring = Collective(mesh, b, pool)
    inputs = upload(mesh, x[:r], dtype=ttnn.float32)
    output = upload(mesh, torch.zeros(r, 2688), dtype=ttnn.float32)
    meta = torch.full((1, 32), -1, dtype=torch.int32)
    table = torch.zeros(16, 8192, dtype=torch.int32)
    mixed_width = 2048 if mode == 2 else 1024
    if n >= 32:
        z = upload(mesh, torch.zeros(4, r, 1280), True)
        mixed = upload(mesh, torch.zeros(4, r, mixed_width), True)
        meta[0, :2] = 0
        table[0, :8] = torch.arange(8, dtype=torch.int32)
        cache = attention.prepare(mesh, 8, 128)
    else:
        # User i sees the same causal prefix as query i in prefill.
        # Clear the appended row to independently verify decode writes.
        pages = [torch.zeros(4, n, 128, 128, dtype=torch.bfloat16) for _ in range(2)]
        for row in range(n):
            meta[0, 2 * row : 2 * row + 2] = row
            table[row, 0] = row
            for p, name in zip(pages, "kv", strict=True):
                p[:, row, :row] = seed[name][:, :row]
        cache = [upload(mesh, v, True) for v in pages]
    metadata = ttnn.to_device(host_tensor(mesh, meta), mesh)
    mapping = ttnn.to_device(host_tensor(mesh, table), mesh)

    def pair():
        for site in (0, 1):
            if n < 32:
                run(
                    mesh,
                    n,
                    x=inputs,
                    output=output,
                    aux=cache,
                    metadata=metadata,
                    pages=mapping,
                    collective=ring,
                    site=site,
                    **layer,
                )
                continue
            if n > 32:
                prompt_projection.project(mesh, inputs, layer, z)
            else:
                run(mesh, 32, "PROJECTION_ONLY", 40, inputs, layer["gamma"], layer["up"], None, z)
            attention_prefill.run(mesh, z, mixed, cache, metadata, mapping, n)
            if n > 32:
                prompt_projection.post(mesh, inputs, mixed, layer, output, ring)
            else:
                run(mesh, 32, "POST_ONLY", 84, inputs, None, mixed, layer["down"], output, collective=ring, site=site)

    print("attention", index, mode, n, flush=True)
    pair()
    observed = download(output, 2688)[:, :n]
    assert torch.isfinite(observed).all() and torch.equal(observed, observed[:1].expand_as(observed))
    us = timing(mesh, pair, n) if timed else None
    if timed:
        torch.testing.assert_close(download(output, 2688)[:, :n], observed, atol=0, rtol=0)
    result = dict(y=observed[0])
    if n >= 32:
        qkv = download(z, 1280)
        result["q"] = query_rows(qkv)
        m = download(mixed, mixed_width).float()
        if mode == 2:
            h, l = m.chunk(2, -1)
            assert torch.count_nonzero(l) > 0
            m = h + l
        result["mixed"] = m.transpose(0, 1).reshape(n, -1)
    err = {name: compare(val, ref[name][:n])["rel"] for name, val in result.items()}
    for i, name in enumerate("kv"):
        values = download(cache[i], 128)
        if n >= 32:
            values = values[:, :n]
            torch.testing.assert_close(values, qkv[:, :, 1024 + i * 128 : 1152 + i * 128], atol=0, rtol=0)
        else:
            values = values[:, ::129]
            torch.testing.assert_close(values, seed[name][:, :n], atol=0, rtol=0)
        assert torch.equal(values[::2], values[1::2])
        err[name] = compare(values[::2].transpose(0, 1), ref[name][:n])["rel"]
        result[name] = values
    print(json.dumps(dict(index=index, n=n, mode=mode, us=us, err=err)), flush=True)
    return result


def exercise(mesh, args):
    pool = CollectivePool(mesh, prompt_pairs=True, fp32_partials=True)
    sampler = Sampler(mesh)
    print("worker L1 and sampler", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    w = Weights()
    assert max(args.sizes) >= 32
    for i in args.layers:
        layer = load_layer(mesh, w, i, "*", 16)
        x = load(args.snapshot / f"residual-{i-1}.pt")[-1024:]
        ref = cpu(x, w, i)
        for mode in args.modes:
            seed = None
            decode = None
            for n in sorted(set(args.sizes), reverse=True):
                result = measure(mesh, pool, layer, x, ref, i, n, mode, seed, i == args.layers[0])
                if n >= 32:
                    if seed is None:
                        seed = result
                    else:
                        for key, val in result.items():
                            want = seed[key][:, :n] if key in ("k", "v") else seed[key][:n]
                            torch.testing.assert_close(val, want, atol=0, rtol=0)
                else:
                    if decode is None:
                        decode = result["y"]
                    else:
                        torch.testing.assert_close(result["y"], decode[:n], atol=0, rtol=0)
            print("exact across tested prompt widths and decode buckets", i, mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[19, 33])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 128, 32, 16, 1])
    parser.add_argument("--modes", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        exercise(dev, args)
    finally:
        ttnn.close_mesh_device(dev)
