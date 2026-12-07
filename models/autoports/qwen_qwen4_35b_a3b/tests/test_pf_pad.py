# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill (tt/prefill.py, standalone, device QSA) of a decode golden's prompt at a given chunk row padding: --buckets
"" (Sp = S rounded to 128) or e.g. "128,512,1024,2048,4096,8192" (the generator's buckets: S = 200 runs at Sp = 512).
Per layer: the exported decode state (GDN S / conv, QSA k / v / ckeys / tail, PLE) pcc vs the golden cache_after_prefill,
and the last-token logits KL. Two runs with different padding: the first layer whose state differs is where pad rows
leak into real rows.

  tools/devjob.sh pfpad 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_pf_pad --buckets 128,512
"""

import argparse
import json
import os

import torch

from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ref import stats
from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

GROOT = "/home/ubuntu/bringup/ref/goldens"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="decode_P200_T8")
    ap.add_argument("--buckets", default="")
    a = ap.parse_args()
    gd = os.path.join(GROOT, a.case)
    idx = json.load(open(os.path.join(gd, "index.json")))
    P = int(idx["P"])
    ids = torch.tensor(idx["token_ids"][:P])
    buckets = tuple(int(b) for b in a.buckets.split(",")) if a.buckets else None
    mesh = open_mesh()
    tag = f"buckets={a.buckets or 'none'}"
    try:
        st = DeviceState(mesh, B=1, max_ctx=P + 1024, layers=range(40))
        pf = PF.Prefill(mesh, qsa=QsaPrefill(mesh, st), buckets=buckets)
        carry, lg = pf.run(ids, chunk=8192)
        ex = pf.export_state(carry)
        for L in range(40):
            ref = torch.load(os.path.join(gd, "cache_after_prefill", f"layer_{L:02d}.pt"))
            out = []
            for k, v in ex.get(L, {}).items():
                g = ref[k]
                if k == "gdn.conv_state":
                    v, g = v[:, 1:], g[:, 1:]
                if k == "ple.ngram_ctx" or v.shape != g.shape:
                    continue
                out.append(f"{k} {stats(v, g)['pcc']:.5f}")
            print(f"[pfpad] {tag} L{L:02d} " + "  ".join(out))
        fin = torch.load(os.path.join(gd, "final.pt"))
        g0 = fin["logits"][0].float()
        lp, lq = torch.log_softmax(g0, -1), torch.log_softmax(lg.float()[: g0.numel()], -1)
        kl = float((lp.exp() * (lp - lq)).sum())
        print(f"[pfpad] {tag} logits KL {kl:.4f} top-1 {int(lg.argmax())}/{int(g0.argmax())}")
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
