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


def check(mesh, ckpt, w, visit, rows, mlp, pipe):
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
    variant = ("INK_STRIPE_VECTOR", "INK_STRIPE_RATIONAL") if pipe else ()
    fn = lambda: front(mesh, visit, w, states, prior, out, mlp=mlp, variant=variant)
    us = traced_us(mesh, fn, repeats=8)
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
    print("front_us", visit, rows, mlp, round(us, 2), "relative", errors)
    assert max(errors) < 0.015


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", type=int, nargs="+", default=[0, 5, 18, 23, 47])
    parser.add_argument("--rows", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--pipe", action="store_true")
    args = parser.parse_args()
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
                    check(mesh, ckpt, w, visit, rows, mlp, args.pipe)
            del w
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
