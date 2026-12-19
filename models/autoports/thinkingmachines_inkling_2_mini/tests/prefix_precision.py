# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate how the first six visits select experts over a real 32K prefix."""

import argparse
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.decoder.graph import cache_pages
from ..tt.decoder.planes import split_qkv
from ..tt.decoder.variants import VARIANTS, schedule, worker_l1_bytes
from ..tt.decoder.weights import load
from ..tt.moe.planes import configure
from ..tt.tail import Tail
from ..tt.wide.graph import Prompt
from ..tt.wide.routes import allocate_records
from .prefix_routes import load as read

ROWS = 2048
LENGTH = 32768
COUNT = 6


def records(tensor):
    def unpack(t):
        bits = ttnn.to_torch(t).view(torch.int32)
        pairs = bits.reshape(-1, 2, 16, 2, 16).transpose(2, 3)
        choice = pairs.reshape(-1, 64, 16)[:, :32, :8].reshape(ROWS, 8)
        assert choice.min() >= 0 and choice.max() < 128 and choice.sort().values.diff(dim=-1).min() > 0
        return choice.contiguous()

    shards = ttnn.get_device_tensors(tensor)
    assert len(shards) == 4
    result = unpack(shards[0])
    for t in shards[1:]:
        torch.testing.assert_close(unpack(t), result, atol=0, rtol=0)
    return result


def run(mesh, args):
    ids = read(Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/long/ids.pt")[:LENGTH].int()
    ckpt = Checkpoint(CHECKPOINT)
    reference = [read(args.root / f"layer_{v:02d}.pt") for v in range(COUNT)]
    expected = read(args.control)[:COUNT]
    assert expected.shape == (COUNT, LENGTH, 8)
    tail = Tail(mesh, ckpt)
    original = [load(mesh, ckpt, i, scaled=True, direct=True, paired=True, signs=True) for i in range(COUNT)]
    pages = torch.randperm(LENGTH // 128, generator=torch.Generator().manual_seed(4071)).int() + 1
    base = schedule(args.variant, 16)
    assert {"INK_QKV_SIGNS", "INK_ROUTE_SUM", "INK_TP_SIGNS", "INK_LOW_REL", "INK_PAIR_ALL"} <= set(base)
    pack = allocate_records(mesh, ROWS)[:COUNT]

    def experiment(mode, extra):
        before = perf_counter()
        flags = (*base, *extra)
        net = SimpleNamespace(mesh=mesh, weights=[w.copy() for w in original], tail=tail, signs=True)
        configure(net, ckpt, 8, signs="INK_ROUTE_SIGNS" in flags)
        split_qkv(
            net, ckpt, 1, full_depth=True, half="INK_HALF_QKV" in flags, signs=True, half_wo="INK_HALF_WO" in flags
        )
        banks = [cache_pages(mesh, len(pages) + 1, variant=flags, visit=i) for i in range(COUNT)]
        prompt = Prompt(net, banks, ROWS, LENGTH, dynamic=True, variant=flags)
        ws = prompt.workspace
        print("prefix experiment", mode, "setup_s", perf_counter() - before, flush=True)
        mismatches = torch.zeros(COUNT, LENGTH, dtype=torch.bool)
        cpu_changes = torch.zeros_like(mismatches)
        router_changes = torch.zeros_like(mismatches)
        errors = torch.zeros(COUNT, LENGTH, 2)
        near = []
        try:
            for start in range(0, LENGTH, ROWS):
                section = slice(start, start + ROWS)
                prompt.update(ids[section], start, pages)
                x = prompt.states[0]
                tail.embed(prompt.tokens, ROWS, out=x)
                saved = x
                for v, w in enumerate(net.weights):
                    y = prompt.states[1 + v % 2]
                    ws.layer(
                        v,
                        w,
                        (saved, x) if v else (x,),
                        (),
                        banks[v],
                        prompt.pages,
                        start,
                        ROWS,
                        y,
                        exact=True,
                        dynamic=True,
                        records=pack[v],
                    )
                    g = reference[v]
                    current = records(pack[v])
                    if mode == "control":
                        torch.testing.assert_close(current, expected[v, section], atol=0, rtol=0)
                    device = current.long().sort().values
                    fp32 = g["router_ids"][section].sort().values
                    mismatches[v, section] = (fp32 != device).any(1)

                    def host(t):
                        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

                    approx = host(ws.router) + host(ws.low_x)
                    for col, (estimate, name) in enumerate(((host(ws.residual), "residual"), (approx, "mlp_input"))):
                        target = g[name][section]
                        assert estimate.shape == target.shape and estimate.isfinite().all()
                        errors[v, section, col] = (
                            1e6 * (estimate - target).norm(dim=1) / target.norm(dim=1).clamp_min(1e-12)
                        )
                    prefix = f"layers.{v}.mlp.gate."
                    weights = ckpt.tensor(prefix + "weight")
                    bias = ckpt.tensor(prefix + "bias")
                    # Contrast an FP32 projection of the TT input with both
                    # the stored CPU choice and the actual device assignment.
                    scores = torch.nn.functional.linear(approx, weights).sigmoid() + bias
                    local = scores.topk(8, sorted=False).indices.sort().values
                    cpu_changes[v, section] = (fp32 != local).any(1)
                    router_changes[v, section] = (device != local).any(1)
                    if v == 0:
                        for i in torch.where(g["margin"][section] < 2e-6)[0]:
                            row = start + int(i)
                            pair = (g["scores"][row] + bias).topk(9).indices[-2:]
                            near.append(
                                (
                                    row,
                                    round(float(g["margin"][row]) * 1e6, 4),
                                    round(float(-scores[i, pair].diff()[0]) * 1e6, 4),
                                    bool(mismatches[v, row]),
                                )
                            )
                    x = y
            print("first margins", mode, near, flush=True)
            print(
                "prefix statistics",
                mode,
                "sets",
                mismatches.sum(1).tolist(),
                "cpu",
                cpu_changes.sum(1).tolist(),
                "router",
                router_changes.sum(1).tolist(),
                "median ppm",
                errors.median(1).values.tolist(),
                "elapsed_s",
                perf_counter() - before,
                flush=True,
            )
        finally:
            prompt.close()
            ttnn.synchronize_device(mesh)

    for label, options in (
        ("control", ()),
        ("router", ("INK_ROUTE_SIGNS",)),
        ("output", ("INK_HALF_WO",)),
        ("inputs", ("INK_HALF_QKV", "INK_SIX_QKV")),
        ("both", ("INK_HALF_QKV", "INK_SIX_QKV", "INK_HALF_WO")),
        ("both_router", ("INK_HALF_QKV", "INK_SIX_QKV", "INK_HALF_WO", "INK_ROUTE_SIGNS")),
    ):
        experiment(label, options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--variant", nargs="+", choices=VARIANTS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(5)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        worker_l1_size=worker_l1_bytes(args.variant),
        trace_region_size=32 << 20,
    )
    try:
        run(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
