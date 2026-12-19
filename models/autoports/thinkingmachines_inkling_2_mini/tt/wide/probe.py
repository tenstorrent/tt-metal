# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check actual projection order and repeated tokens at each prompt chunk width."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..attention.packing import injected_projections
from ..decoder.weights import load, put
from ..platform_probe import traced_us
from ..roofline import VISITS
from .program import front


def timeline(counters, visit, rows, mlp, blocks, variant):
    # Only down producers populate stamps 7 and 8. The paired lane
    # schedule gives the second half of the sums to workers 8–15.
    paired = {"INK_WIDE_PIPE", "INK_LOCAL_CTRL", "INK_CTRL_SPLIT_DOWN"}.issubset(variant)
    producers = 16 if paired else 8
    data = ttnn.to_torch(ttnn.get_device_tensors(counters)[0]).long().view(-1, 24, 16)
    indices = (
        [14, 0, 1, 2, 3]
        + ([4, 5] if blocks > 1 else [])
        + (list(range(6, 12)) if 18 <= visit < 42 else [])
        + [12, 13, 15]
    )
    for group, d in enumerate(data):
        peak = [
            ((d[: producers if i in (7, 8) else 24, i] - d[0, 14] + 2**31) % 2**32 - 2**31).max().item()
            for i in indices
        ]
        print(
            "wide_timeline",
            visit,
            rows,
            mlp,
            group,
            dict(zip(indices[1:], (round((a - b) / 1350, 3) for a, b in zip(peak[1:], peak)))),
            flush=True,
        )


def check(mesh, ckpt, w, visit, rows, mlp, pipe, modes, compare, profile):
    print("wide front", visit, rows, mlp)

    def golden(v):
        return torch.load(
            Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32" / f"layer_{v:02d}.pt",
            weights_only=True,
            map_location="cpu",
        )

    def upload(x):
        return put(mesh, x.repeat(rows // 32, 1))

    index = VISITS[visit]
    g = golden(visit)
    xs = list(g["blocks"].unbind(1))
    if mlp and index % 6 == 0:
        xs.append(g["input"])
    xs.append(g["residual" if mlp else "input"])
    states = [upload(t) for t in xs]
    prior = []
    if 18 <= visit < 42:
        d = golden(17 if visit < 30 else 29)
        prior = [upload(d["blocks"][:, -1]), upload(d["output"])]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, 2304 if mlp else 2240]),
        ttnn.bfloat16 if mlp else ttnn.float32,
        ttnn.ROW_MAJOR_LAYOUT if mlp else ttnn.TILE_LAYOUT,
        mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    variant = ("INK_STRIPE_VECTOR", "INK_STRIPE_RATIONAL") if pipe else tuple(modes)
    low_x = None
    if mlp and "INK_MOE_LOW_X" in variant:
        low_x = ttnn.allocate_tensor_on_device(
            out.shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
    groups = 3 if not mlp and (prior or index % 6 == 5) else 1
    participants = min(rows // 32 * groups, 4)
    counters = None

    def fn():
        front(mesh, visit, w, states, prior, out, mlp=mlp, variant=variant, low_x=low_x, counters=counters)

    us = traced_us(mesh, fn, repeats=8)
    if compare or profile:

        def outputs():
            for t in [out] if low_x is None else [out, low_x]:
                for dev in ttnn.get_device_tensors(t):
                    yield ttnn.to_torch(dev).clone()

        base = list(outputs())
        for extra in compare:
            variant = (*modes, *extra)
            duration = traced_us(mesh, fn, repeats=8)
            for x, y in zip(base, outputs(), strict=True):
                torch.testing.assert_close(x, y, atol=0, rtol=0)
            print("front_compare", visit, rows, mlp, round(us, 2), round(duration, 2), extra, flush=True)
        if profile:
            counters = ttnn.allocate_tensor_on_device(
                ttnn.Shape([participants * 24, 16]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            for variant in (tuple(modes), *(tuple(modes) + tuple(extra) for extra in compare)):
                print("wide_profile", variant, flush=True)
                fn()
                ttnn.synchronize_device(mesh)
                timeline(counters, visit, rows, mlp, len(xs), variant)
                for x, y in zip(base, outputs(), strict=True):
                    torch.testing.assert_close(x, y, atol=0, rtol=0)
            counters = None
    if pipe:
        base = [ttnn.to_torch(dev).clone() for dev in ttnn.get_device_tensors(out)]
        variant = (*variant, "INK_WIDE_PIPE")
        piped = traced_us(mesh, fn, repeats=8)
        for ref, dev in zip(base, ttnn.get_device_tensors(out)):
            torch.testing.assert_close(ref, ttnn.to_torch(dev), atol=0, rtol=0)
        print("pipelined_us", visit, rows, mlp, round(us, 2), round(piped, 2), flush=True)
    weights = ckpt.layer(index, experts=None)
    errors = []
    for rank, dev in enumerate(ttnn.get_device_tensors(out)):
        actual = ttnn.to_torch(dev).float().reshape(rows // 32, 32, -1)
        ref = (
            g["mlp_input"]
            if mlp
            else injected_projections(g, weights, rank, list(range(32))).transpose(0, 1).reshape(32, -1)
        )
        torch.testing.assert_close(actual, actual[:1].expand_as(actual), atol=0, rtol=0)
        errors.append(float((actual[0] - ref).norm() / ref.norm()))
        if low_x is not None:
            low = ttnn.to_torch(ttnn.get_device_tensors(low_x)[rank]).float().view_as(actual)
            torch.testing.assert_close(low, low[:1].expand_as(low), atol=0, rtol=0)
            errors.append(float((actual[0] + low[0] - ref).norm() / ref.norm()))
    print("front_us", visit, rows, mlp, round(us, 2), "relative", errors)
    assert max(errors) < 0.015
    return out, low_x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", type=int, nargs="+", default=[0, 5, 18, 23, 47])
    parser.add_argument("--rows", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--pipe", action="store_true")
    parser.add_argument("--variant", nargs="+", default=[])
    parser.add_argument("--compare", nargs="+", action="append", default=[])
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.pipe and (args.variant or args.compare or args.profile):
        parser.error("Use INK_WIDE_PIPE in --variant to profile or compare the pipelined path")
    torch.set_num_threads(3)
    ckpt = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        for visit in args.visits:
            w = load(mesh, ckpt, VISITS[visit])
            for rows in args.rows:
                for mlp in (False, True):
                    check(mesh, ckpt, w, visit, rows, mlp, args.pipe, args.variant, args.compare, args.profile)
            del w
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
