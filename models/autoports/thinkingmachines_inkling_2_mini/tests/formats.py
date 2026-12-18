# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Identify reduction error with fixed FP32 inputs to QKV and to the top-eight router."""

import argparse
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt import packing
from ..tt.attention.packing import half_rhs
from ..tt.layer import projection_probe
from ..tt.roofline import VISITS
from .products import compare
from .projection import upload


def scale(t):
    return 2.0 ** math.floor(math.log2(32000.0 / t.abs().max().item()))


def encode(x, right=False):
    power = scale(x)
    t = x * power
    half = half_rhs(t / 512) if right else t.masked_fill(t.abs() < 2**-14, 0).half()
    assert torch.isfinite(half).all()
    value = half.float() / power
    return half.view(torch.bfloat16), value, power


def evaluate(mesh, packed, x, route=False):
    assert torch.equal(packed, packed.bfloat16().float())
    dst = ttnn.allocate_tensor_on_device(
        ttnn.Shape([70, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    words, rounded, power = encode(packed, True)
    base = upload(mesh, packed, not route)
    high = upload(mesh, words, not route)

    def run(a, w, half):
        src = upload(mesh, a, route)
        desc = projection_probe(src, w, dst, half=half)
        ttnn.generic_op([src, w, dst], desc)
        data = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(dst)])
        if route:
            return torch.cat(
                [data[:, i : i + 4].transpose(1, 2).reshape(4, 32, 128) for i in (0, 52, 61)], dim=1
            ).reshape(384, 128)
        return data.flatten(0, 1)

    def bf(t):
        return run(t, base, False)

    def fp16(t):
        words, value, m = encode(t)
        return run(words, high, True) / (m * power), value

    upper = x.bfloat16().float()
    rem = bf(x - upper)
    yield "bf16_pair", bf(upper) + rem
    wide, hi = fp16(x)
    low, _ = fp16(x - hi)
    yield "fp16_pair", wide + low
    if not route:
        owners = torch.tensor([0] * 52 + [1] * 9 + [2] * 9).repeat(4)
        compare("fp16_engine", wide, hi.double()[owners].bmm(rounded.double()))
        same, term = fp16(upper)
        compare("fp16_identical", same, term.double()[owners].bmm(rounded.double()))
        print(
            "format cast error",
            float((upper - term).norm() / upper.norm()),
            float((packed - rounded).norm() / packed.norm()),
            flush=True,
        )
        rank = upper.abs().view(-1, 8).argsort().argsort().view_as(upper)
        for width in (1, 2, 4):
            many = bf(upper.masked_fill(rank >= 8 - width, 0))
            few = bf(upper.masked_fill(rank < 8 - width, 0))
            yield f"largest_{width}", many + few + rem
        for count in (2, 4):
            groups = rank // (8 // count)
            yield f"magnitude_{count}", sum(bf(upper * (groups == i)) for i in range(count)) + rem
    for count in (2, 4, 8):
        groups = torch.arange(2304) % count
        yield f"lanes_{count}", sum(bf(upper * (groups == i)) for i in range(count)) + rem


def check(mesh, ckpt, visit, root, projection):
    def load(part):
        return torch.load(root / part / f"layer_{visit:02d}.pt", weights_only=True, mmap=True, map_location="cpu")

    w = ckpt.layer(VISITS[visit], experts=None)
    if projection:
        print("projection", visit, flush=True)
        g = load("micro_fp32")
        packed = torch.cat([packing.projection(w, r) for r in range(4)])
        x = torch.stack([g[k + "_input"] for k in "qkv"])
        owners = torch.tensor([0] * 52 + [1] * 9 + [2] * 9).repeat(4)
        ref = x.double()[owners].bmm(packed.double())
        for name, y in evaluate(mesh, packed, x):
            compare(name, y, ref)
    # Use four distinct rank inputs. The first four output blocks of
    # each Q/K/V group cover all 128 expert scores in the same order.
    weight = w["mlp.gate.weight"]
    bias = w["mlp.gate.bias"]
    tiles = weight.view(4, 32, 2304).transpose(1, 2)
    packed = tiles[torch.arange(70) % 4]
    packed[61:65] = tiles
    for corpus in ("short", "tail32k"):
        g = load(corpus)
        x = g["mlp_input"]
        expected = g["router_ids"].sort().values
        assert torch.equal((g["scores"] + bias).topk(8).indices.sort().values, expected)
        ref = F.linear(x, weight)
        delta = {}
        for chunk in x.split(384):
            data = F.pad(chunk, (0, 0, 0, 384 - len(chunk))).view(12, 32, 2304)
            for name, y in evaluate(mesh, packed, data, True):
                delta.setdefault(name, []).append(y[: len(chunk)])
        for name, pieces in delta.items():
            y = torch.cat(pieces)
            assert torch.isfinite(y).all()
            chosen = (y.sigmoid() + bias).topk(8).indices.sort().values
            err = float((y - ref).norm() / ref.norm())
            assert err < 0.001, (visit, name, err)
            print("router", visit, corpus, name, len(x), int((chosen != expected).any(-1).sum()), err, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visits", nargs="+", type=int, default=range(48))
    args = parser.parse_args()
    torch.set_num_threads(5)
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts"
    ckpt = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024)
    try:
        for v in args.visits:
            check(mesh, ckpt, v, root, v in (0, 5, 18, 47))
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
