# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Whole-model prefill (tt/prefill.py, 40 layers + PLE + final mixer / LM head) of the decode goldens' prompt vs the
state decode continues from: decode_P200_T8 / decode_P3000_T8 cache_after_prefill (per layer: GDN recurrent state,
conv state; QSA k / v / compressed keys / tail; PLE conv state + n-gram ctx) and the last-token logits vs final.pt
(logits row 0 = position P - 1). Optional chunked run (--chunk) checks the continuation path gives the same state.

  tools/devjob.sh pf_state 1800 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_state.py --case decode_P200_T8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ref import stats  # noqa: E402

GROOT = "/home/ubuntu/bringup/ref/goldens"


def kl_top1(lg, ref):
    p = torch.log_softmax(ref.double(), -1)
    q = torch.log_softmax(lg.double(), -1)
    kl = (p.exp() * (p - q)).sum().item()
    return kl, int(lg.argmax()) == int(ref.argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="decode_P200_T8")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    gd = os.path.join(GROOT, a.case)
    idx = json.load(open(os.path.join(gd, "index.json")))
    P = int(idx["P"])
    ids = torch.tensor(idx["token_ids"][:P])
    mesh = open_mesh()
    res = {}
    try:
        t0 = time.time()
        pf = PF.Prefill(mesh, layers=range(a.layers), head=a.layers == 40)
        print(f"load {time.time() - t0:.0f}s")
        t0 = time.time()
        carry, lg = pf.run(ids, chunk=a.chunk)
        print(f"prefill P={P} chunk={a.chunk}: {time.time() - t0:.2f}s (incl. compile)")
        st = pf.export_state(carry)
        worst = {}
        for L in range(a.layers):
            ref = torch.load(os.path.join(gd, "cache_after_prefill", f"layer_{L:02d}.pt"))
            r = {}
            for k, v in st.get(L, {}).items():
                g = ref[k]
                if k == "gdn.conv_state":
                    v, g = v[:, 1:], g[:, 1:]
                if k in ("ple.ngram_ctx",):
                    r[k] = bool(torch.equal(v.long(), g.long()))
                    continue
                if v.shape != g.shape:
                    r[k] = f"shape {list(v.shape)} vs {list(g.shape)}"
                    continue
                r[k] = stats(v, g)
                worst[k] = min(worst.get(k, 1.0), r[k]["pcc"])
            res[L] = r
            print(f"layer {L}: " + "  ".join(f"{k} {v['pcc']:.6f}/{v['rel']:.1e}" if isinstance(v, dict) else
                                            f"{k} {v}" for k, v in r.items()))  # fmt: skip
        if lg is not None:
            fin = torch.load(os.path.join(gd, "final.pt"))
            kl, top1 = kl_top1(lg, fin["logits"][0])
            res["logits"] = dict(stats(lg, fin["logits"][0]), kl=kl, top1=top1)
            print(f"last-token logits: {res['logits']}")
        print("worst pcc per state kind:", worst)
        res["timing"] = pf.timing
    finally:
        close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
