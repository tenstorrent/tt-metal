# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device-only MoE diagnostic for the FP32 outer-factor and two-term input experiments."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint, dequantize
from ..platform_probe import traced_us
from ..roofline import VISITS
from .probe import cpu_packed, program, stats, upload, validate_grid
from .program import pack


def scaled_pack(ckpt, index):
    prefix = f"layers.{index}.mlp."
    w = {"mlp.gate." + k: ckpt.tensor(prefix + "gate." + k) for k in ("weight", "bias")}
    factors = torch.ones(128, 2)
    for col, stem in enumerate(("w13", "w2")):
        key = "experts." + stem + "_weight"
        name = prefix + key
        if name + "_amax" in ckpt.files:
            factors[:, col] = ckpt.raw(name + "_amax").float() / ckpt.raw(name + "_outer_scale_denominator").float()
            inner = dequantize(
                ckpt.raw(name), ckpt.raw(name + "_scale"), torch.ones(128), torch.ones(1), dtype=torch.bfloat16
            )
        else:
            inner = ckpt.tensor(name, dtype=torch.bfloat16)
        w["mlp." + key] = inner
    return [pack(w, r) for r in range(4)], factors


def check(mesh, root, ckpt, visit, modes):
    g = torch.load(root / f"layer_{visit:02d}.pt", weights_only=True)
    packed, factors = scaled_pack(ckpt, VISITS[visit])
    router, bias = packed[0][:2]
    coeff = torch.zeros(32, 32)
    coeff[:16, :16] = factors.view(16, 16)
    weights = [upload(mesh, router), upload(mesh, bias)]
    for column in (2, 3):
        weights.append(upload(mesh, torch.cat([p[column] for p in packed]), shard=True))
    weights.append(upload(mesh, coeff))
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([144, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    x = g["mlp_input"][:16]
    hi = x.bfloat16().float()
    lo = (x - hi).bfloat16().float()

    for mode in modes:
        low_x = "X" in mode
        packed_x = torch.cat([hi, lo if low_x else torch.zeros_like(hi)]).bfloat16()
        tensors = [upload(mesh, packed_x), *weights, out]
        true_x = hi + lo if low_x else hi
        scores = (true_x @ router.float()).transpose(0, 1).flatten(1).sigmoid()
        ids = (scores + bias[:, 0].flatten()).topk(8).indices
        assert torch.equal(ids.sort(1).values, g["router_ids"][:16].sort(1).values)
        scale = scores.gather(1, ids)
        scale = scale / scale.sum(1, keepdim=True) * 8
        expected = cpu_packed(packed, true_x, ids, scale, factors=factors, low_a="A" in mode)
        prev = None
        for rows in (1, 16):
            print("visit", visit, "mode", mode, "rows", rows, flush=True)
            desc = program(tensors, rows, 3, precision=mode.replace("S", ""))
            us = traced_us(mesh, lambda: ttnn.generic_op(tensors, desc), repeats=16)
            data = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
            partials = data[:, :72].transpose(1, 2).reshape(4, 32, 2304)[:, :rows]
            records = data[:, 72:].reshape(4, 72, 2, 16, 2, 16).transpose(3, 4).reshape(4, 72, 64, 16)
            record = records[:, 0, 16 : 16 + rows]
            timing = records.flatten(2).view(torch.int32)[:, :, 768:].long()
            spent = ((timing[:, :, 55] - timing[:, :, 0]) % 2**32).median().item() / 1350
            dev_ids = record[:, :, :8].view(torch.int32).long()
            dev_scale = record[:, :, 8:]
            delta = float((dev_scale - scale[:rows]).abs().max())
            result = (partials[0] + partials[1]) + (partials[2] + partials[3])
            err, gain = stats(result, g["moe"][:rows])
            rank, _ = stats(partials, expected[:, :rows])
            print(
                f"trace {us:.2f} us stage {spent:.2f} us rel {err:.7g} gain {gain:.7g} rank {rank:.7g} route {delta:.7g}",
                flush=True,
            )
            assert torch.equal(dev_ids, ids[:rows].expand_as(dev_ids))
            assert delta < 0.005
            assert err < 0.015 and abs(gain - 1) < 0.005 and rank < 0.007
            if prev is not None:
                torch.testing.assert_close(prev, result[:1], rtol=0, atol=0)
            prev = result[:1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visits", nargs="+", type=int, default=[0, 5, 18, 23, 47])
    ap.add_argument("--modes", nargs="+", choices=["S", "A", "X", "XA"], default=["S", "A", "X", "XA"])
    args = ap.parse_args()
    root = Path(os.environ["TT_METAL_HOME"])
    golden = root / "models/autoports/thinkingmachines_inkling_2_mini/reference/artifacts/micro_fp32"
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), worker_l1_size=1368 * 1024, l1_small_size=24576, trace_region_size=33554432
    )
    try:
        validate_grid(mesh, root)
        for visit in args.visits:
            check(mesh, golden, ckpt, visit, args.modes)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
