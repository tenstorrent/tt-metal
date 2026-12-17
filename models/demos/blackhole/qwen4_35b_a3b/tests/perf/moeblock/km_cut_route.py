# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C5 (KV_TWOTILE_K7 s4, D-796): cut ``kc/route_proxy_A.npz`` (ids int16 [U, steps, L, 8]) into the ``route_idx {layer: [windows, rows, 8]}`` files of ``bench_cmm_pcc.py --real_routing``.  Host only.

A window = ``W`` consecutive steps of ``B`` users, compact row ``j B + u`` (iface I1).  ``--part`` picks the rows of the window:
  half0 / half1   rows 0..31 / 32..63 of the 64-row B = 8 W = 8 round (the two 32-row tiles; ``bench_cmm_pcc --rows 32`` reads exactly them, u0 = 0)
  blocks          every 8-row block of the window as its own window ([windows * W, 8, 8]; the K2a rows-8 floor: 8 calls per round)
  all             the whole [windows, B W, 8]
Windows do not overlap.  The three files of one (B, W) are cut from the same windows, so case ``real{i}`` of half0 and half1 (same generator seed in the bench) is ONE round.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch


def cut(ids: np.ndarray, n, layers, B: int, W: int, part: str) -> dict:
    """ids [U, steps, L, 8] -> {layer: int16 tensor}; users 0..B-1, windows of W consecutive valid steps."""
    if ids.shape[0] < B:
        raise ValueError(f"{ids.shape[0]} users < B = {B}")
    steps = min(int(v) for v in np.asarray(n)[:B])
    nwin = steps // W
    if nwin < 1:
        raise ValueError(f"{steps} steps < W = {W}")
    rows = B * W
    out = {}
    for li, layer in enumerate(layers):
        x = torch.from_numpy(ids[:B, : nwin * W, li, :].astype(np.int16))  # [B, nwin W, 8]
        x = x.reshape(B, nwin, W, 8).permute(1, 2, 0, 3).reshape(nwin, rows, 8)  # row j B + u
        if part == "all":
            y = x
        elif part in ("half0", "half1"):
            if rows % 32:
                raise ValueError(f"{rows} rows are not whole 32-row tiles")
            t = int(part[-1])
            if (t + 1) * 32 > rows:
                raise ValueError(f"{part}: only {rows // 32} tiles")
            y = x[:, 32 * t : 32 * t + 32]
        elif part == "blocks":
            if rows % 8:
                raise ValueError(f"{rows} rows are not whole 8-row blocks")
            y = x.reshape(nwin * (rows // 8), 8, 8)  # window-major, block m = rows 8m .. 8m+7
        else:
            raise ValueError(part)
        out[int(layer)] = y.contiguous()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="/home/ttuser/ssinghal/qwen4_program/kc/route_proxy_A.npz")
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--W", type=int, default=8)
    ap.add_argument("--part", required=True, choices=["half0", "half1", "blocks", "all"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.npz)
    torch.save({"route_idx": cut(d["ids"], d["n"], d["layers"], a.B, a.W, a.part)}, a.out)
    print("wrote", a.out)
