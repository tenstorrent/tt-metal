# SPDX-License-Identifier: Apache-2.0
"""Full batched dense FFN on the first 16 real positions and all four ranks."""

import argparse
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..check_dense import check, check_ffn_tp
from ..dense import Dense
from ..probe import traced_us
from .dense import bind_dense
from .wide import Boundary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[1, 3, 69, 71])
    p.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--readers", type=int, default=3)
    p.add_argument("--dense-tp", action="store_true")
    p.add_argument("--wide-fp32", action="store_true")
    p.add_argument("--retain", type=int, choices=(0, 1, 2, 4, 6, 7), default=0, help="Retention at B16")
    p.add_argument("--wide-dense", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        b = Boundary(mesh, wide_fp32=args.wide_fp32)
        if args.retain:
            b.retain_decode = 1
        for index in args.layers:
            print("loading dense", index, flush=True)
            layer = Dense(mesh, ckpt, index, args.readers)
            layer.wide_dense = args.wide_dense
            layer.dense_tp = args.dense_tp
            if args.retain:
                layer.wide.retain_mode = args.retain
            ref = torch.load(args.goldens / f"layer_{index-1:02d}.pt", weights_only=True, mmap=True, map_location="cpu")
            res = b.alloc(9, ref["post_attention"][:16], dtype=b.residuals[0].dtype)
            out = b.edge if index == 71 else b.residuals[1]
            for batch in args.batches:
                print("dense layer", index, "batch", batch, flush=True)
                op, x, update = bind_dense(layer, b, 0, res, out, batch)
                other, _, _ = bind_dense(layer, b, 1, res, out, batch)
                op()
                if args.dense_tp:
                    check_ffn_tp(b.sites[0][0], update, batch)
                assert check("normalized", x, ref["ffn_input"][:batch])
                assert check("update", update, ref["ffn_output"][:batch])
                assert check("output", out, ref["output"][:batch])
                eager = [ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(out)]
                us = traced_us(mesh, lambda: (other(), op()), group=8) / 2
                assert check("replay output", out, ref["output"][:batch])
                for a, t in zip(eager, ttnn.get_device_tensors(out)):
                    assert torch.equal(a[:, :, :, : 288 * batch], ttnn.to_torch(t)[:, :, :, : 288 * batch])
                print(f"dense {index} B{batch} {us:.3f} us weights {73.728/us:.2%} peak", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
