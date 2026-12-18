# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate matrix-engine error with identical operands, real amplitudes and known sums."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt import packing
from ..tt.layer import projection_probe
from ..tt.roofline import VISITS
from .projection import upload


def compare(label, actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    x, y = actual.double(), expected.double()
    err = (x - y).norm() / y.norm()
    gain = (x * y).sum() / y.square().sum()
    left = (x - y * gain).norm() / y.norm()
    mask = y.ne(0)
    same = (x[mask] == y[mask]).double().mean()
    print(
        "product",
        label,
        "relative",
        f"{err:.8g}",
        "gain_ppm",
        round(float(gain - 1) * 1e6, 3),
        "remaining",
        f"{left:.8g}",
        "equal",
        round(float(same), 6),
        flush=True,
    )


def check(mesh, ckpt, visit):
    print("visit", visit, flush=True)
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    d = torch.load(golden / f"layer_{visit:02d}.pt", weights_only=True, map_location="cpu")
    w = ckpt.layer(VISITS[visit], experts=None)
    packed = torch.cat([packing.projection(w, r) for r in range(4)])
    assert torch.equal(packed, packed.bfloat16().float())
    x = torch.stack([d[k + "_input"] for k in "qkv"])
    bf = x.bfloat16().float()
    owners = torch.tensor([0] * 52 + [1] * 9 + [2] * 9).repeat(4)
    dst = ttnn.allocate_tensor_on_device(
        ttnn.Shape([70, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    base = upload(mesh, packed, True)

    def run(a, b=base):
        src = upload(mesh, a)
        desc = projection_probe(src, b, dst)
        ttnn.generic_op([src, b, dst], desc)
        return torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(dst)])

    def exact(a):
        return a.double()[owners].bmm(packed.double())

    ideal = exact(bf)
    ref = exact(x)
    y = run(bf)
    compare("dense", y, ideal)
    compare("two_term", y + run(x - bf), ref)
    ix = torch.arange(2304)
    for n in (1, 2, 4, 8, 16, 32, 128, 512, 1024):
        part = bf * (ix < n)
        compare(f"k{n}", run(part), exact(part))
    for n in (2, 4, 8):
        for name, groups in [("contiguous", ix // (2304 // n)), ("lanes", ix % n), ("tiles", ix // 32 % n)]:
            total = sum(run(bf * (groups == i)) for i in range(n))
            compare(f"{name}_{n}", total, ideal)
    for bits in (0, 2, 3, 4, 5, 6):
        shift = 23 - bits
        raw = bf.view(torch.int32)
        hi = ((raw + (1 << (shift - 1))) & (-1 << shift)).view(torch.float32)
        lo = bf - hi
        assert torch.equal(hi.bfloat16().float() + lo.bfloat16().float(), bf)
        compare(f"mantissa_{bits}", run(hi) + run(lo), ideal)
    for label, perm in [
        ("shuffle", torch.randperm(2304, generator=torch.Generator().manual_seed(77))),
        ("input", bf.square().mean((0, 1)).argsort()),
        ("weight", packed.square().mean((0, 2)).argsort()),
    ]:
        compare(label, run(bf[:, :, perm], upload(mesh, packed[:, perm, :], True)), ideal)
    # Test sign symmetry and exact power-of-two scale invariance.
    compare("negate", -run(-bf), ideal)
    compare("scaled", run(bf * 32) / 32, ideal)
    compare("scaled_delta", run(bf * 32) / 32, y)
    compare("negate_delta", -run(-bf), y)
    torch.testing.assert_close(y, run(bf), rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", type=int, nargs="+", default=[0, 5, 18, 47])
    opts = parser.parse_args()
    torch.set_num_threads(6)
    ckpt = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024)
    try:
        for v in opts.visits:
            check(mesh, ckpt, v)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
