# SPDX-License-Identifier: Apache-2.0
"""Check shared TP4 prefill boundary with host-generated partials."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..dense import BF16, Wide
from ..probe import traced_us
from .check import verify
from .connection import Exchange
from .mixer import Sync, allocate


def upload(mesh, host, sharded=False):
    mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if sharded else ttnn.ReplicateTensorToMesh(mesh)
    value = ttnn.from_torch(host.contiguous(), dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
    return ttnn.to_device(value, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def check(mesh, b, w, gold, rows, timing):
    x = allocate(mesh, rows, 3072)
    res = upload(mesh, gold["input"][:rows].reshape(rows * 3, 3072))
    out = allocate(mesh, rows * 3, 3072)
    update = allocate(mesh, rows, 3072)
    target = gold["attention_output"][:rows]
    # Distinct rank contributions reveal dropped or duplicated sources.
    partial = upload(mesh, torch.cat([target * f for f in (0.125, -0.25, 0.5, 0.625)]), True)
    print("uploaded", flush=True)
    op = b.plan(w, res, x, partial, update, out, rows, None, Sync(mesh)).bind([], [])
    print("launch", flush=True)
    op()
    ttnn.synchronize_device(mesh)
    print("synchronized", flush=True)
    good = verify("x", x, [gold["attention_input"][:rows]] * 4, 0.015)
    good &= verify("update", update, [target] * 4, 0.01)
    good &= verify("output", out, [gold["post_attention"][:rows]] * 4, 0.015)
    if good and timing:
        us = traced_us(mesh, op, group=2)
        print(f"wide {rows} rows {us:.3f} us, {us/rows:.3f} us/token")
    return good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[128])
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--links", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    goldens = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    gold = torch.load(goldens / "layer_00.pt", weights_only=True, mmap=True)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        b = Exchange(mesh, links=args.links)
        w = Wide(mesh, lambda key: ckpt("layers.0." + key), "attention")
        for rows in args.rows:
            print("TP4 boundary", rows, flush=True)
            assert check(mesh, b, w, gold, rows, args.timing)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
