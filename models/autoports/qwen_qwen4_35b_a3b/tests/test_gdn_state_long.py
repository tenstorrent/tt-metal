# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GDN recurrent state after a prefill of the 32K long prompt through the model's first GDN layers (Prefill, layers
0..2), chip 0 (value heads 0..7), vs the fp32 reference states (the generator agent's ref_gdn_long.py output).
Bounds: the decode-built state's error, L0 / L1 / L2 0.007 / 0.023 / 0.021. QWEN4_PF_OPTS selects the GDN path.
  SNAPSHOT=1 tools/devjob.sh gdn_state 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_gdn_state_long
"""

from __future__ import annotations

import argparse
import json

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

PROMPT = "/home/ubuntu/bringup/ref/accuracy_tt/p16_decbuild/long_B1.pt"
REF = "/home/ubuntu/bringup/ref/gdn_long_bisect/ref_gdn_32768.pt"
BOUND = {0: 0.007, 1: 0.023, 2: 0.021}


def rel(a, b):
    return float((a - b).norm() / b.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--len", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ids = torch.tensor(torch.load(PROMPT, map_location="cpu", weights_only=False)["token_ids"][: a.len])
    ref = torch.load(REF, map_location="cpu")
    mesh = open_mesh()
    res = dict(len=a.len, chunk=a.chunk, opts=__import__("os").environ.get("QWEN4_PF_OPTS", ""))
    try:
        pf = PF.Prefill(mesh, layers=range(a.layers), head=False)
        carry, _ = pf.run(ids, chunk=a.chunk, logits=False)
        ok = True
        for L in sorted(carry.gdn):
            S = ttnn.to_torch(ttnn.get_device_tensors(carry.gdn[L]["S"])[0]).float().reshape(8, 128, 128)
            r = ref[L]["S"][:8].float()
            e, eT = rel(S, r), rel(S, r.transpose(-1, -2))
            heads = [round(rel(S[h], r[h]), 4) for h in range(8)]
            res[L] = dict(rel=e, rel_T=eT, heads=heads)
            ok = ok and e <= BOUND.get(L, 1.0)
            print(f"L{L:02d} S rel vs fp32 ref {e:.4f} (transposed {eT:.4f}; bound {BOUND.get(L)}); per head {heads}")
        print("PASS" if ok else "FAIL")
    finally:
        close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
