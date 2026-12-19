# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare contraction-lane sums across rows or eight independent destination tiles."""

import os
from pathlib import Path

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt import packing
from ..tt.decoder.planes import half_weights
from ..tt.layer import projection_probe
from ..tt.platform_probe import traced_us
from ..tt.roofline import VISITS
from .local_planes import program
from .projection import upload
from .scaled_projection import half


def encode(x, scaled):
    if scaled:
        a, e = torch.frexp(x)
        h = half(torch.ldexp((a * 128).round() / 128, e), 6)
        l = half(x - h.float() / 64, 13)
        return torch.stack((h, l), 2).view(torch.bfloat16), 2.0**-21, 2.0**-28
    h = x.bfloat16()
    return torch.stack((h, (x - h.float()).bfloat16()), 2), 1.0, 1.0


def fold(x):
    # Two tokens, two terms and eight K classes fill one 32-row tile.
    assert x.shape == (3, 2, 2, 2304)
    mask = torch.eye(8, dtype=torch.bool).repeat(1, 288)
    raw = x.view(torch.int16).unsqueeze(-2)
    return torch.where(mask, raw, 0).reshape(3, 32, 2304).view(torch.bfloat16)


def combine(x):
    a = x.view(280, 2, 2, 8, 32)
    for _ in range(3):
        a = a[..., 0::2, :] + a[..., 1::2, :]
    return a.squeeze(-2)


def measure(mesh, ckpt, visit):
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    data = torch.load(root / f"layer_{visit:02d}.pt", weights_only=True, map_location="cpu")
    weights = ckpt.layer(VISITS[visit], experts=None)
    w = torch.cat([packing.projection(weights, r) for r in range(4)])
    x = torch.stack([data[k + "_input"] for k in "qkv"])
    owners = torch.tensor([0] * 52 + [1] * 9 + [2] * 9).repeat(4)
    exact = x.double()[owners].bmm(w.double())
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([70, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    for scaled in (False, True):
        b = upload(mesh, half_weights(w) if scaled else w.bfloat16(), True)
        planes, high_scale, low_scale = encode(x, scaled)

        def run(value, folded):
            a = upload(mesh, value)
            spec = (
                projection_probe(a, b, out, half=scaled)
                if folded
                else program(a, b, out, True, False, eighths=True, half=scaled, lane=True)
            )

            def launch():
                ttnn.generic_op([a, b, out], spec)

            launch()
            us = traced_us(mesh, launch)
            y = torch.cat([ttnn.to_torch(r).float().clone() for r in ttnn.get_device_tensors(out)])
            assert torch.isfinite(y).all()
            return y, us

        ref_hi, hi_us = run(planes[:, :, 0].contiguous(), False)
        ref_lo, lo_us = run(planes[:, :, 1].contiguous(), False)
        ref = torch.stack((ref_hi, ref_lo), 2)
        rms = float(((ref_hi * high_scale + ref_lo * low_scale).double() - exact).norm() / exact.norm())
        assert rms < 5e-6
        times = []
        for i in (0, 4, 14, 30):
            values = planes[:, i : i + 2]
            packed = fold(values)
            y, us = run(packed, True)
            times.append(us)
            got = combine(y)
            expected = ref[:, i : i + 2]
            print(
                "fold",
                visit,
                scaled,
                i,
                "us",
                round(us, 3),
                "full",
                round(hi_us + lo_us, 3),
                "ppm",
                rms * 1e6,
                "changed",
                int((got != expected).sum()),
                flush=True,
            )
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
        print("fold median", visit, scaled, torch.tensor(times).median().item(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    checkpoint = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        for v in (0, 5, 18, 47):
            measure(device, checkpoint, v)
    finally:
        ttnn.close_mesh_device(device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
