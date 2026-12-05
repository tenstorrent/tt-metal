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
    ap.add_argument("--ref", default=REF, help="fp32 reference states for this --len (ref_gdn_long.py output)")
    ap.add_argument("--qsa", default="device", choices=["torch", "device"])
    ap.add_argument("--dump", default="", help="save chip-0 states per layer (GDN S, conv hist) + last logits")
    a = ap.parse_args()
    ids = torch.tensor(torch.load(PROMPT, map_location="cpu", weights_only=False)["token_ids"][: a.len])
    ref = torch.load(a.ref, map_location="cpu")
    mesh = open_mesh()
    res = dict(len=a.len, chunk=a.chunk, opts=__import__("os").environ.get("QWEN4_PF_OPTS", ""))
    try:
        qsa = None
        qls = [L for L in range(a.layers) if L in PF.QSA_LAYERS]
        if qls and a.qsa == "device":
            from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
            from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

            st = DeviceState(mesh, B=1, max_ctx=a.len + 128, layers=qls)
            qsa = QsaPrefill(mesh, st, layers=qls)
        head = a.layers == 40  # logits only for the whole model; the head weights load anyway (the embedding)
        pf = PF.Prefill(mesh, layers=range(a.layers), head=True, qsa=qsa)
        carry, lg = pf.run(ids, chunk=a.chunk, logits=head)
        if a.dump:
            c0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
            D = {L: dict(S=c0(cs["S"]).reshape(8, 128, 128), hist=c0(cs["hist"])) for L, cs in carry.gdn.items()}
            D["logits"] = None if lg is None else torch.as_tensor(lg).float().flatten()
            D["ple_conv"] = carry.ple_conv
            D["ple_ctx"] = carry.ple_ctx
            torch.save(D, a.dump)
        ok = True
        for L in sorted(carry.gdn):
            S = ttnn.to_torch(ttnn.get_device_tensors(carry.gdn[L]["S"])[0]).float().reshape(8, 128, 128)
            if L not in ref or (a.ref == REF and a.len != 32768):
                continue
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
