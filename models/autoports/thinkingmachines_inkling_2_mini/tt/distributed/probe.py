# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare row partitioning to replication across four chips using non-repeating states."""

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
from ..wide.program import front
from . import RowExchange

BASE = (
    "INK_STRIPE_VECTOR",
    "INK_STRIPE_RATIONAL",
    "INK_STRIPE_REUSE",
    "INK_TILED_PAIR",
    "INK_LOW_QKV",
    "INK_MOE_LOW_X",
    "INK_SHARED_COEFF",
    "INK_CORRECT_CTRL",
    "INK_RNE_PACK",
    "INK_WIDE_PIPE",
)


def check(exchange, ckpt, visit, w, rows, mlp, variant):
    mesh = exchange.fabric.mesh
    print("checking", visit, rows, mlp, flush=True)

    def golden(v):
        return torch.load(
            Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32" / f"layer_{v:02d}.pt",
            weights_only=True,
            map_location="cpu",
        )

    def upload(x):
        # Keep the first tile for FP32 checks. Make every subsequent
        # tile different to detect offsets, rank order and stale slots.
        data = x.repeat(rows // 32, 1)
        data[32:] += 0.005 * x.square().mean().sqrt() * torch.randn_like(data[32:])
        return put(mesh, data)

    index = VISITS[visit]
    g = golden(visit)
    xs = list(g["blocks"].unbind(1))
    if mlp and index % 6 == 0:
        xs.append(g["input"])
    xs.append(g["residual" if mlp else "input"])
    states = [upload(x) for x in xs]
    prior = []
    if 18 <= visit < 42:
        prev = golden(17 if visit < 30 else 29)
        prior = [upload(prev["blocks"][:, -1]), upload(prev["output"])]

    def output():
        if mlp:
            return [put(mesh, torch.full((rows, 2304), float("nan"), dtype=torch.bfloat16)) for _ in range(2)]
        return [put(mesh, torch.full((rows, 2240), float("nan")), tile=True)]

    expected = output()
    actual = output()
    args = (visit, w, states, prior)
    opts = dict(mlp=mlp, variant=variant)

    def base():
        front(mesh, *args, expected[0], low_x=expected[1] if mlp else None, **opts)

    def candidate():
        exchange.front(*args, actual[0], low_x=actual[1] if mlp else None, **opts)

    before = traced_us(mesh, base, repeats=8)
    after = traced_us(mesh, candidate, repeats=8)
    weights = ckpt.layer(index, experts=None)
    errors = []
    for rank in range(4):

        def copy(t):
            return ttnn.to_torch(ttnn.get_device_tensors(t)[rank]).float()

        for x, y in zip(actual, expected, strict=True):
            torch.testing.assert_close(copy(x), copy(y), rtol=0, atol=0)
        data = sum(copy(x)[:32] for x in actual)
        ref = (
            g["mlp_input"]
            if mlp
            else injected_projections(g, weights, rank, list(range(32))).transpose(0, 1).reshape(32, -1)
        )
        errors.append(float((data - ref).norm() / ref.norm()))
    print("distributed_us", visit, rows, mlp, round(before, 2), round(after, 2), "relative", errors, flush=True)
    assert max(errors) < 0.015


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", nargs="+", type=int, default=[18, 23, 0, 5, 47])
    parser.add_argument("--rows", nargs="+", type=int, default=[512, 128, 1024, 2048])
    parser.add_argument("--extra", nargs="*", default=[])
    args = parser.parse_args()
    torch.manual_seed(718)
    torch.set_num_threads(3)
    ckpt = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        exchange = RowExchange(mesh, multicast="INK_ROW_CAST" in args.extra)
        for visit in args.visits:
            w = load(mesh, ckpt, VISITS[visit])
            for rows in args.rows:
                for mlp in (True, False):
                    check(exchange, ckpt, visit, w, rows, mlp, (*BASE, *args.extra))
            del w
        del exchange
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
