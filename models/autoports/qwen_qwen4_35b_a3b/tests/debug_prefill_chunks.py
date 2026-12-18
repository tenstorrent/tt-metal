#!/usr/bin/env python3
"""Reproducer (no adapter): Qwen4Prefill over the same 306-token prompt split into different chunk sequences.
fp32 reference for this prompt (CPU, qwen4_ref): top-1 248044 (p 0.372), p[1242] = 1.2e-4.
Each split runs in its own slot with its own blocks; prints top-1, p(248044), KL vs the unsplit run."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "tt"))
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402

SPLITS = [
    [306],
    [256, 306],
    [192, 200, 256, 306],
    [200, 256, 306],
    [192, 256, 306],
    [192, 200, 306],
    [200, 306],
    [192, 306],
    [100, 306],
    [64, 128, 192, 256, 306],
]


def kl(a, b):
    pa, pb = torch.log_softmax(a.double(), -1), torch.log_softmax(b.double(), -1)
    return float((pa.exp() * (pa - pb)).sum())


def main():
    base = torch.load("/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt")["tokens"].tolist()
    toks = base[:256] + base[1000:1050]
    mesh = open_q4_mesh(50000000)
    try:
        W = Qwen4Weights(mesh).load_all(verbose=False)
        st = Qwen4State(mesh, W.cfg, num_blocks=len(SPLITS) * 8 + 8, max_blocks_per_user=8)
        P = Qwen4Prefill(mesh, W, st)
        ref = None
        for si, ends in enumerate(SPLITS):
            slot = si
            st.page_table[slot] = np.arange(8 + si * 8, 16 + si * 8)
            p0 = 0
            for e in ends:
                lg = P.prefill(toks[p0:e], slot, p0)
                p0 = e
            lg = lg.float()
            if ref is None:
                ref = lg
            p = torch.softmax(lg.double(), -1)
            print(
                f"SPLIT {ends}: top1 {int(lg.argmax())} p248044 {float(p[248044]):.3f} p1242 {float(p[1242]):.3f} "
                f"KL vs unsplit {kl(lg, ref):.4f}",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
