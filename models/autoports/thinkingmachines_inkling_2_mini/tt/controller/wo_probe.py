# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check grouped masked WO against the scalar kernels and the per-rank CPU reference."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.planes import half_weights
from ..decoder.weights import put
from ..packing import output
from ..platform_probe import traced_us
from ..roofline import VISITS
from ..wide.output import MASK_MODES, project
from .fold_probe import half_pair
from .plane_probe import narrow_wo


def wide_check(mesh, weights, rows, values, expected, narrow, *, half, fused=False, grid=False):
    samples = []
    for value in values:
        data = value.repeat(rows // 32, 1)
        data[32:] += 0.005 * value.square().mean().sqrt() * torch.randn_like(data[32:])
        samples.append(data)
    if half:
        pairs = [half_pair(v) for v in samples]
        high, low = [a for a, _ in pairs], [b for _, b in pairs]
    else:
        high = [v.bfloat16() for v in samples]
        low = [(v - h.float()).bfloat16() for v, h in zip(samples, high, strict=True)]
    x = put(mesh, high, tile=True)
    correction = put(mesh, low, tile=True)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, 2304]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    baseline = []
    base = ("INK_HALF_WO",) if half else ()
    overlaps = ((),) if half else ((), ("INK_WO_MASK_PIPE",))
    if fused:
        overlaps += (("INK_WO_FUSE",),)
    if grid:
        overlaps = ((), ("INK_WO_FUSE",), ("INK_WO_FUSE", "INK_WO_GRID"))
    for mode in ((), *((m,) for m in MASK_MODES)):
        for overlap in overlaps:
            if grid and (not mode) != (not overlap):
                continue
            flags = base + mode + overlap

            def run(variant=flags):
                return project(mesh, x, weights, out, low=correction, local=True, variant=variant)

            # Initialize the result with a different product before each trial
            # so a missing write cannot silently reproduce the reference.
            project(mesh, correction, weights, out, low=correction, local=True, variant=base)
            us = traced_us(mesh, run, repeats=8)
            errors = []
            for rank, dev in enumerate(ttnn.get_device_tensors(out)):
                actual = ttnn.to_torch(dev)
                torch.testing.assert_close(actual[:16], narrow[rank], atol=0, rtol=0)
                if flags != base:
                    torch.testing.assert_close(actual, baseline[rank], atol=0, rtol=0)
                else:
                    baseline.append(actual.clone())
                errors.append(float((actual[:32] - expected[rank]).norm() / expected[rank].norm()))
            print("wo_us", rows, "+".join(flags) or "base", round(us, 2), "relative", max(errors), flush=True)
            assert len(errors) == 4 and max(errors) < 1e-5


def check(mesh, visits, sizes, *, half=False, fused=False, grid=False):
    ckpt = Checkpoint(CHECKPOINT)
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    for visit in visits:
        print("loading", visit, flush=True)
        params = ckpt.layer(VISITS[visit], experts=None)
        signs = [1, -1, 1, -1] if half else [1] * 4
        if half:
            dense = [half_weights(output(params, rank) * signs[rank], shift=16) for rank in range(4)]
        else:
            dense = [output(params, rank).bfloat16() for rank in range(4)]
        weights = put(mesh, dense, tile=True)
        saved = torch.load(golden / f"layer_{visit:02}.pt", map_location="cpu", weights_only=True)
        values = (saved["context"].flatten(1) * saved["gate"]).chunk(4, dim=1)
        shards = params["attn.wo_ud.weight"].chunk(4, dim=1)
        expected = [v.double() @ shard.double().T * sign for v, shard, sign in zip(values, shards, signs, strict=True)]
        narrow = narrow_wo(mesh, weights, values, half=half)
        blocked = narrow_wo(mesh, weights, values, block=True, half=half)
        for scalar, group in zip(narrow, blocked, strict=True):
            torch.testing.assert_close(scalar, group, atol=0, rtol=0)
        print("decode exact", visit, flush=True)
        for rows in sizes:
            wide_check(mesh, weights, rows, values, expected, narrow, half=half, fused=fused, grid=grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rows", type=int, choices=(128, 288, 512, 736, 1024, 2048), nargs="+", default=[128, 512, 2048]
    )
    parser.add_argument("--visits", type=int, nargs="+", default=[18, 23, 0, 47])
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--fused", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(310)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1328 * 1024, trace_region_size=33554432
    )
    try:
        check(device, args.visits, args.rows, fused=args.fused, grid=args.grid)
        if args.half:
            torch.manual_seed(310)
            check(device, args.visits, args.rows, half=True, fused=args.fused, grid=args.grid)
    finally:
        ttnn.close_mesh_device(device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
