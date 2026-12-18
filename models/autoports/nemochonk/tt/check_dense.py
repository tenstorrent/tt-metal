# SPDX-License-Identifier: Apache-2.0
"""Layer checks on every TP rank from real teacher-forced wide residuals."""

import argparse
from pathlib import Path

import torch

import ttnn

from ..reference.fp32 import Checkpoint, snapshot_path
from .dense import Dense, Exchange, flat, ring
from .probe import traced_us


def check(name, tensor, ref, *, halves=False, separate=False):
    def read(t):
        data = ring.tile_rows_to_flat(ttnn.to_torch(t).float(), ref.numel() * (3 if separate else 2 if halves else 1))
        if separate:
            assert halves
            all_parts = data.reshape(-1, 3, 3072)
            assert torch.allclose(all_parts[:, 0], all_parts[:, 1:].sum(1), rtol=0.005, atol=1e-8)
            data = all_parts[:, 1:]
        return data.reshape(-1, 2, 3072).sum(1).flatten() if halves else data

    actual = [read(t) for t in ttnn.get_device_tensors(tensor)]
    y = ref.flatten().float()
    a = actual[0]
    pcc = torch.corrcoef(torch.stack((a, y)))[0, 1]
    rel = (a - y).norm() / y.norm()
    gain = a.dot(y) / y.dot(y)
    same = all(torch.equal(a, v) for v in actual)
    print(
        f"{name} PCC={pcc:.7f} rel={rel:.6f} gain={gain:.6f} same={same} first={a[:4].tolist()} fp32={y[:4].tolist()}"
    )
    return same and pcc > 0.999 and rel < 0.04 and abs(gain - 1) < 0.02


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[1, 3, 69, 71])
    p.add_argument("--positions", type=int, nargs="+", default=[0, 17, 235, 511])
    p.add_argument("--readers", type=int, default=3)
    p.add_argument("--wide-fp32", action="store_true")
    a = p.parse_args()
    dtype = ttnn.float32 if a.wide_fp32 else ttnn.bfloat16
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    good = True
    try:
        boundary = Exchange(mesh)
        for index in a.layers:
            gold = torch.load(a.goldens / f"layer_{index-1:02d}.pt", map_location="cpu", weights_only=True)
            layer = Dense(mesh, ckpt, index, a.readers)
            for pos in a.positions:
                print("layer", index, "position", pos)
                res = flat(mesh, 9, gold["post_attention"][pos], dtype=dtype)
                out = flat(mesh, 9, dtype=dtype)
                op, x, update = layer.bind(boundary, 0, res, out)
                op()
                good &= bool(check("normalized", x, gold["ffn_input"][pos]))
                good &= bool(check("update", update, gold["ffn_output"][pos]))
                good &= bool(check("output", out, gold["output"][pos]))
                if not good:
                    break
            if not good:
                break
            other, _, _ = layer.bind(boundary, 1, res, out)
            us = traced_us(mesh, lambda: (op(), other()), group=8) / 2
            print(f"layer {index} {us:.3f} us DRAM {73.728/us:.2%}")
            good &= bool(check("traced output", out, gold["output"][pos]))
    finally:
        ttnn.close_mesh_device(mesh)
    assert good


if __name__ == "__main__":
    main()
