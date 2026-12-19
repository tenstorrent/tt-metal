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


def check_ffn_tp(recv, update, batch, routed=None, *, label="FFN"):
    """Decode the actual TP payload, preserving the diagnostic's rank and expansion order."""

    def read(tensor, pages, count):
        ranks = []
        for t in ttnn.get_device_tensors(tensor):
            raw = ring.tile_rows_to_flat(ttnn.to_torch(t), batch * pages * 1024)
            # Multirow dense sites reserve 16 pages even though only 12 are written.
            ranks.append(raw.reshape(batch, -1)[:, :count].contiguous())
        assert len(ranks) == 4 and all(torch.equal(ranks[0], rank) for rank in ranks[1:]), "TP replicas differ"
        return ranks[0]

    width = 3072 if routed is None else 4096
    pages = 12 if batch == 1 and routed is None else 16
    recv_bits = read(recv, pages, 4 * width).view(torch.int16)
    bits = recv_bits.view(batch, 4, width)[..., :3072]
    magnitude = bits.int() & 0x7FFF
    assert ((magnitude >= 128) & (magnitude < 0x7C80)).all(), f"Invalid {label} TP code"
    a, b, c, d = (bits - 128).view(torch.float16).float().unbind(1)
    expected = (a + b) + (c + d)
    if routed is not None:
        expected += read(routed, 3, 3072).float()
    actual = read(update, 3, 3072)
    assert torch.isfinite(actual).all()
    # Allow half a BF16 ulp and FP32 addition rounding at the diagnostic pack.
    torch.testing.assert_close(actual.float(), expected, rtol=0.00391, atol=1e-7)
    diff = (actual != expected.bfloat16()).sum().item()
    print(f"{label} TP B{batch} replicas exact, diagnostic differences vs nearest BF16 {diff}/{actual.numel()}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[1, 3, 69, 71])
    p.add_argument("--positions", type=int, nargs="+", default=[0, 17, 235, 511])
    p.add_argument("--readers", type=int, default=3)
    p.add_argument("--wide-fp32", action="store_true")
    p.add_argument("--dense-tp", action="store_true")
    p.add_argument("--retain", type=int, choices=(0, 1, 2, 4, 6, 7))
    p.add_argument("--wide-dense", action="store_true")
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
            layer.wide_dense = a.wide_dense
            layer.dense_tp = a.dense_tp
            if a.retain is not None:
                layer.wide.retain_mode = a.retain
            for pos in a.positions:
                print("layer", index, "position", pos)
                res = flat(mesh, 9, gold["post_attention"][pos], dtype=dtype)
                out = flat(mesh, 9, dtype=dtype)
                op, x, update = layer.bind(boundary, 0, res, out)
                op()
                if a.dense_tp:
                    check_ffn_tp(boundary.sites[0][0], update, 1)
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
