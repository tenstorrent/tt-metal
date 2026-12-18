# SPDX-License-Identifier: Apache-2.0
"""Compare a whole recurrent layer against saved carry-in and residuals."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ..reference.fp32 import Checkpoint, snapshot_path
from .check_dense import check
from .dense import Exchange, flat
from .gdp.cases import fixtures
from .mixer import Mixer
from .probe import traced_us


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 7, 70])
    parser.add_argument("--positions", type=int, nargs="+", default=[0, 17, 235, 511])
    parser.add_argument("--readers", type=int, default=4)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    goldens = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    good = True
    try:
        b = Exchange(mesh)
        for i in args.layers:
            gold = torch.load(goldens / f"layer_{i:02d}.pt", weights_only=True, mmap=True)
            print("Loading mixer", i)
            layer = Mixer(mesh, ckpt, i, readers=args.readers)

            layer.stage.compact = args.compact
            layer.stage.depth = args.depth

            def w(key):
                return ckpt(f"layers.{i}.attention." + key)

            _, h, s, _, _, _ = fixtures(w, gold["attention_input"], args.positions)
            for j, pos in enumerate(args.positions):
                print("mixer", i, "position", pos)
                layer.stage.reset(h[j], s[j])
                res = flat(mesh, 9, gold["input"][pos])
                out = flat(mesh, 9)
                op, x, update = layer.bind(b, 0, res, out)
                op()
                good &= bool(check("normalized", x, gold["attention_input"][pos]))
                good &= bool(check("update", update, gold["attention_output"][pos]))
                good &= bool(check("output", out, gold["post_attention"][pos]))
                if not good:
                    break
            if not good:
                break
            other, _, _ = layer.bind(b, 1, res, out)
            us = traced_us(mesh, lambda: (op(), other()), group=8) / 2
            print(f"mixer {i} {us:.3f} us")
    finally:
        ttnn.close_mesh_device(mesh)
    assert good


if __name__ == "__main__":
    main()
