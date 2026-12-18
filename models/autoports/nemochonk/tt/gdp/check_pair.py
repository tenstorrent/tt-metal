# SPDX-License-Identifier: Apache-2.0
"""Compare a fused GDP prefill plus both projections to the serial CPU baseline."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..attention import upload
from ..mixer import Mixer
from ..probe import traced_us
from .cases import fixtures, state_tiles
from .check import verify
from .mixer import ProjectionPair


def check(layer, gold, w, start, rows, timing):
    mesh = layer.mesh_device
    print("GDP prefill start", start, "rows", rows, flush=True)
    inputs = gold["attention_input"]
    if start + rows > len(inputs):
        print("Microbenchmark using cycled input rows beyond the short corpus.")
        inputs = inputs.repeat(((start + rows + len(inputs) - 1) // len(inputs), 1))
    p, h, s, y, nh, ns = fixtures(w, inputs, range(start, start + rows), endpoints=True)
    target = [torch.nn.functional.linear(a.flatten(1), b) for a, b in zip(y.chunk(4, 1), w("wo.weight").chunk(4, 1))]
    layer.stage.reset(h, s)
    x = upload(mesh, inputs[start : start + rows])
    op, projected, mixed, partial = ProjectionPair(layer).bind(x, rows)
    op()
    good = verify("projected", projected, p.chunk(4, 1), 0.01)
    good &= verify("history", layer.stage.history, nh.chunk(4), 0.01)
    good &= verify("state", layer.stage.state, [state_tiles(a) for a in ns.chunk(4)], 0.03)
    good &= verify("gated", mixed, y.chunk(4, 1), 0.04)
    good &= verify("partial", partial, target, 0.04)
    if good and timing:
        us = traced_us(mesh, op, group=2)
        print(f"prefill pair {rows} rows {us:.3f} us, {us/rows:.3f} us/token")
    return good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 70])
    parser.add_argument("--rows", type=int, nargs="+", default=[128])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    goldens = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        for i in args.layers:
            print("GDP mixer", i, flush=True)
            gold = torch.load(goldens / f"layer_{i:02d}.pt", weights_only=True, mmap=True)
            layer = Mixer(mesh, ckpt, i)

            def w(key):
                return ckpt(f"layers.{i}.attention." + key)

            for rows in args.rows:
                assert check(layer, gold, w, args.start, rows, args.timing)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
