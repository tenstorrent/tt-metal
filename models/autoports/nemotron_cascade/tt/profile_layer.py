# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure normal traces and sampled in-kernel writer completion times on one layer."""

import argparse
import statistics
import time

import torch

import ttnn

from . import attention
from .collective import Collective
from .layer import Weights, run, upload
from .model import host_tensor, load_layer, vocabulary


def collective_timing(ts, kind):
    # Compare the last worker at each milestone on each chip. Raw wall clocks
    # need not be aligned across chips. Subtract a local reference before max
    # so readings remain ordered across the 32-bit counter wrap.
    pub = 10 if kind == "E" else 5
    stages = ts[:, :84, [7, pub, pub + 1, 8, 9]]
    rel = (stages - stages[:, :1, :1] + 2**31) % 2**32 - 2**31
    last = rel.amax(dim=1)
    skew = last[:, 0] - rel[:, :, 0].median(dim=1).values
    print("TP producer skew (last minus median cycles per chip)", skew.tolist())
    print("TP tail cycles per chip [publish, wait for peers, read, add and store]", last.diff(dim=1).tolist())
    # At each site, a helper starts sending only after receiving all 42
    # contributions. The fastest observed post-publication wait bounds the
    # communication component without charging early workers' idle time.
    links = rel.view(len(ts), 2, 42, 5).amax(dim=2)
    print("TP post-publication wait cycles per chip and link", (links[:, :, 2] - links[:, :, 1]).tolist())


def profile(
    mesh,
    weights,
    source,
    idx,
    batch,
    reps,
    union,
    context=0,
    read_noc0=True,
    *,
    full_columns=True,
    active_math=None,
    split=None,
    dual_expert=None,
    early_collect=False,
    decode_ring=False,
):
    kind = {0: "M", 1: "E", 5: "*", 52: "head"}[idx]
    if context and (kind != "*" or not 0 < context <= 1048576):
        raise ValueError("Only synthetic GQA histories of 1..1048576 preceding tokens are supported")
    print("profile", idx, kind, "B", batch, "context", context, flush=True)
    timing = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)
    data = source["hidden"][idx, :batch]
    inputs = upload(mesh, torch.nn.functional.pad(data, (0, 0, 0, 32 - batch)))
    meta = torch.full((16, 2), -1, dtype=torch.int32)
    meta[:batch, 0] = torch.arange(batch)
    meta[:batch, 1] = context
    args = dict(metadata=ttnn.to_device(host_tensor(mesh, meta.view(1, 32)), mesh))
    if idx == 52:
        args.pop("metadata")  # Only partial 128-token head calls consume prompt metadata.
        gamma = upload(mesh, weights["backbone.norm_f.weight"].expand(32, -1))
        head = vocabulary(mesh, weights)
        out = upload(mesh, torch.zeros(4, 32, 32768), True)
        args.update(mode="LM_HEAD", width=1024, gamma=gamma, up=head, down=None)
    else:
        args.update(load_layer(mesh, weights, idx, kind, batch))
        out = upload(mesh, torch.zeros(32, 2688))
        args.update(collective=Collective(mesh, batch), route_union=union and idx == 1)
        if kind == "*":
            table = torch.zeros((16, 8192), dtype=torch.int32)
            pages = context // 128 + 1
            count = batch * pages
            if context == 1048576:
                table[:batch] = torch.arange(8192)
                count = 8192 + 16
                args.update(full_cache=True)
                print("shared prefix pages", 8192)
            elif count <= 8192:
                table[:batch, :pages] = torch.arange(count).view(batch, pages)
            else:
                # Exercise full-length reads at large synthetic batches. Each
                # sequence reads its own KV stream, sharing read-only pages.
                count = pages + batch - 1
                table[:batch, : pages - 1] = torch.arange(pages - 1)
                table[:batch, pages - 1] = torch.arange(pages - 1, count)
                print("shared prefix pages", pages - 1)
            if context:
                cache = [upload(mesh, torch.randn(count, 128, 128, dtype=torch.bfloat16)) for _ in range(2)]
            else:
                cache = attention.prepare(mesh, count, 128)
            args.update(pages=ttnn.to_device(host_tensor(mesh, table), mesh), aux=cache)

    args["read_noc0"] = read_noc0
    args["full_columns"] = full_columns
    args["active_math"] = active_math
    args["split"] = split
    args["early_collect"] = early_collect
    args["decode_ring"] = decode_ring
    if idx == 1:
        args["dual_expert"] = dual_expert

    def step(site, clock=None):
        run(mesh, batch, x=inputs, output=out, timing=clock, site=site, **args)

    step(0)
    step(1)
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        step(0)
        step(1)
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    samples = []
    for _ in range(5):
        ttnn.synchronize_device(mesh)
        start = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        samples.append((time.perf_counter() - start) * 5e5 / reps)
    ttnn.release_trace(mesh, trace)
    print(f"{kind} us {statistics.median(samples):.3f}", samples)
    if idx != 52:
        ranks = [ttnn.to_torch(t).view(32, -1)[:batch] for t in ttnn.get_device_tensors(out)]
        assert all(torch.equal(t, ranks[0]) for t in ranks)
        actual = ranks[0].float()
        gold = source["hidden"][idx + 1, :batch]
        if context:
            print("synthetic first row norm", float(actual[0].norm()))
        else:
            print("first row residual relative L2", float((actual[0] - gold[0]).norm() / gold[0].norm()))
        assert torch.isfinite(actual).all()
    if active_math or dual_expert:
        before = [ttnn.to_torch(t).view(32, -1)[:batch].clone() for t in ttnn.get_device_tensors(out)]
        args["active_math"] = False
        args["early_collect"] = False
        args["decode_ring"] = False
        args["dual_expert"] = 0
        step(0)
        step(1)
        for i, t in enumerate(ttnn.get_device_tensors(out)):
            torch.testing.assert_close(ttnn.to_torch(t).view(32, -1)[:batch], before[i], rtol=0, atol=0)
        print("active math identical", idx, flush=True)
        args["active_math"] = active_math
        args["early_collect"] = early_collect
        args["decode_ring"] = decode_ring
        args["dual_expert"] = dual_expert if idx == 1 else 0
    step(0, timing)
    step(1, timing)
    ttnn.synchronize_device(mesh)
    ts = torch.stack([ttnn.to_torch(t).to(torch.int64) for t in ttnn.get_device_tensors(timing)])
    if kind != "head":
        collective_timing(ts, kind)
    stages = {
        "M": [1, 2, 3, 4, 7, 8, 9],
        "E": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "*": [1, 2, 3, 4, 7, 8, 9],
        "head": [1, 2, 9],
    }[kind]
    prev = 0
    for k in stages:
        d = ((ts[:, :84, k] - ts[:, :84, prev]) % 2**32).float()
        print(f"writer {prev}..{k} median cycles {d.median().item():.0f} max {d.max().item():.0f}")
        prev = k
    if kind == "*":
        leaves = min(96, context // 128 + 1)
        depth = (leaves - 1).bit_length()
        while leaves > 100 // batch:
            leaves = (leaves + 1) // 2
            depth -= 1
        root = [3, 10, *range(11, 11 + 2 * depth), 25, 26, 4]
        dt = (ts[:, 0, root[1:]] - ts[:, 0, root[:-1]]) % 2**32
        print("GQA root cycles", root, dt.median(dim=0).values.tolist())
        count = ts[..., 27]
        valid = count > 0
        if valid.any():
            for column, key in ((28, "issue and read"), (29, "wait for free CB")):
                avg = ts[..., column][valid] / count[valid]
                peak = ts[..., column + 2][valid].max()
                print(f"GQA cycles per full page {key}, median {avg.median():.0f}, maximum {peak}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", nargs="+", type=int, default=[1, 0, 5, 52])
    parser.add_argument("--contexts", type=int, nargs="+", default=[0])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--reps", type=int, default=40)
    parser.add_argument("--union", action="store_true")
    parser.add_argument("--read-noc0", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--full-columns", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--active-math", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--split", type=int, default=None, choices=[0, 1, 50, 60, 70])
    parser.add_argument("--dual-expert", type=int, nargs="+", default=[None])
    parser.add_argument("--early-collect", action="store_true")
    parser.add_argument("--decode-ring", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=32000000,
    )
    try:
        source = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
        weights = Weights()
        for i in opts.layers:
            for ctx in opts.contexts if i == 5 else [0]:
                torch.manual_seed(502)
                for dual in opts.dual_expert if i == 1 else [0]:
                    print("dual expert", dual, flush=True)
                    profile(
                        dev,
                        weights,
                        source,
                        i,
                        opts.batch,
                        opts.reps,
                        opts.union,
                        context=ctx,
                        read_noc0=opts.read_noc0,
                        full_columns=opts.full_columns,
                        active_math=opts.active_math,
                        split=opts.split,
                        dual_expert=dual,
                        early_collect=opts.early_collect,
                        decode_ring=opts.decode_ring,
                    )
    finally:
        ttnn.close_mesh_device(dev)
