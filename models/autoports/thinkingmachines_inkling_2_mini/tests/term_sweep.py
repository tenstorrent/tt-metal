# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check masked projections using four or eight accumulator tiles on real Q, K and V inputs."""

import os
from pathlib import Path

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt import packing
from ..tt.decoder.planes import half_weights
from ..tt.platform_probe import traced_us
from ..tt.roofline import VISITS
from .local_planes import program
from .projection import upload
from .scaled_projection import half


def measure(mesh, ckpt, visit):
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    data = torch.load(root / f"layer_{visit:02d}.pt", weights_only=True, map_location="cpu")
    w = ckpt.layer(VISITS[visit], experts=None)
    weights = torch.cat([packing.projection(w, r) for r in range(4)])
    x = torch.stack([data[k + "_input"] for k in "qkv"])
    owners = torch.tensor([0] * 52 + [1] * 9 + [2] * 9).repeat(4)
    exact = x.double()[owners].bmm(weights.double())
    b = upload(mesh, half_weights(weights), True)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([70, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    def read():
        result = torch.cat([ttnn.to_torch(t).float().clone() for t in ttnn.get_device_tensors(out)])
        assert torch.isfinite(result).all()
        return result

    def run(t, groups, two):
        a = upload(mesh, t.view(torch.bfloat16))
        spec = program(a, b, out, True, groups == 4, half=True, eighths=groups == 8, two_phase=two)

        def launch():
            ttnn.generic_op([a, b, out], spec)

        launch()
        ref = read()
        us = traced_us(mesh, launch)
        result = read()
        torch.testing.assert_close(result, ref, atol=0, rtol=0)
        return result, round(us, 2)

    for bits in (6, 7, 8, 9, 10):
        frac, exponent = torch.frexp(x)
        power = 1 << (bits + 1)
        high = half(torch.ldexp(torch.round(frac * power) / power, exponent), 6)
        low = half(x - high.float() / 64, 16)
        for groups in (4, 8):
            bottom, low_us = run(low, groups, False)
            reference = None
            for two in (False, True) if bits == 6 else (False,):
                top, high_us = run(high, groups, two)
                delta = (top * (2.0**-21) + bottom * (2.0**-31)).double() - exact
                gain = float((delta * exact).sum() / exact.square().sum())
                error = float(delta.norm() / exact.norm())
                print(
                    "term",
                    visit,
                    bits,
                    groups,
                    "two",
                    two,
                    "us",
                    high_us,
                    low_us,
                    "ppm",
                    error * 1e6,
                    gain * 1e6,
                    "exact",
                    reference is not None and torch.equal(top, reference),
                    flush=True,
                )
                if not two:
                    assert error < 5e-6
                    reference = top


if __name__ == "__main__":
    torch.set_num_threads(4)
    ckpt = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        for v in (0, 5, 18, 47):
            measure(mesh, ckpt, v)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
