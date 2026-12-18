# SPDX-License-Identifier: Apache-2.0
"""Full TP4 DSA layer, including indexer projections and cache writes."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ..reference.fp32 import Checkpoint, snapshot_path
from .attention import Attention, upload
from .check_dense import check
from .dense import Exchange, flat
from .dsa.check import compare, projections
from .mixer import Mixer
from .probe import traced_us


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, nargs="+", default=[5, 12, 21, 30, 39, 48, 57, 64])
    p.add_argument("--positions", type=int, nargs="+", default=[0, 17, 235, 511])
    a = p.parse_args()
    ckpt = Checkpoint(snapshot_path())
    goldens = Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short"
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    good = True
    try:
        b = Exchange(mesh)
        for i in a.layers:
            print("loading DSA", i)
            layer = Mixer(mesh, ckpt, i, Attention, readers=3)
            gold = torch.load(goldens / f"layer_{i:02d}.pt", weights_only=True, mmap=True)

            def w(key):
                return ckpt(f"layers.{i}.attention." + key)

            _, kv, _, ik, _ = projections(gold["attention_input"], w)
            table = upload(mesh, torch.arange(16, dtype=torch.int32)[None])
            for pos in a.positions:
                print("DSA", i, "position", pos)
                cache = kv.clone()
                keys = ik.clone()
                cache[pos:] = torch.nan
                keys[pos:] = torch.nan
                data = upload(mesh, cache)
                idx = upload(mesh, keys)
                positions = upload(mesh, torch.full((1, 16), pos, dtype=torch.int32))
                layer.stage.cache = (positions, table, data, idx, 32)
                res = flat(mesh, 9, gold["input"][pos])
                out = flat(mesh, 9)
                op, x, update = layer.bind(b, 0, res, out)
                op()
                good &= bool(check("normalized", x, gold["attention_input"][pos]))
                good &= bool(check("update", update, gold["attention_output"][pos]))
                good &= bool(check("output", out, gold["post_attention"][pos]))
                for name, tensor, expected in (("kv", data, kv), ("indexer key", idx, ik)):
                    values = [ttnn.to_torch(t)[pos].float() for t in ttnn.get_device_tensors(tensor)]
                    good &= compare(name, values[0], expected[pos]) and all(torch.equal(values[0], v) for v in values)
                if not good:
                    break
            if not good:
                break
            other, _, _ = layer.bind(b, 1, res, out)
            us = traced_us(mesh, lambda: (op(), other()), group=8) / 2
            print(f"DSA {i} {us:.3f} us")
            good &= bool(check("traced", out, gold["post_attention"][pos]))
    finally:
        ttnn.close_mesh_device(mesh)
    assert good


if __name__ == "__main__":
    main()
