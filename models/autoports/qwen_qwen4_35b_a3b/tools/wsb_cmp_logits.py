#!/usr/bin/env python3
"""Compare two F2 logits dumps (tools/wsb_f2.sh) [steps, B, V]: bitwise, else per row the max KL(a || b) and top-1
changes with the top-1 / top-2 gap of each side (near-tie < 0.1 nat).  Usage: wsb_cmp_logits.py dirA dirB"""
import glob
import os
import sys

import torch

A, Bd = sys.argv[1], sys.argv[2]
for fa in sorted(glob.glob(f"{A}/*.pt")):
    fb = os.path.join(Bd, os.path.basename(fa))
    if not os.path.exists(fb):
        print(f"{os.path.basename(fa)}: missing in {Bd}")
        continue
    a, b = torch.load(fa).double(), torch.load(fb).double()
    if a.shape != b.shape:
        print(f"{os.path.basename(fa)}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
        continue
    if torch.equal(a, b):
        print(f"{os.path.basename(fa)}: BITWISE EQUAL {tuple(a.shape)}")
        continue
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (la.exp() * (la - lb)).sum(-1)
    ta, tb = a.argmax(-1), b.argmax(-1)
    flips = (ta != tb).nonzero().tolist()

    def gap(l):
        v = l.topk(2, -1).values
        return v[..., 0] - v[..., 1]

    ga, gb = gap(la), gap(lb)
    bad = [(s, r, float(ga[s, r]), float(gb[s, r])) for s, r in flips if not (ga[s, r] < 0.1 and gb[s, r] < 0.1)]
    print(
        f"{os.path.basename(fa)}: DIFFER max|d| {float((a - b).abs().max()):.4g}, KL mean {float(kl.mean()):.3g} max "
        f"{float(kl.max()):.3g}, top-1 changes {len(flips)} (not near-tie: {len(bad)} {bad[:4]})"
    )
