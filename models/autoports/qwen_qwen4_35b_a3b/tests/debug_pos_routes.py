#!/usr/bin/env python3
"""Where does a chaotic position diverge? One-shot prefill of the short golden (154 tokens) with the QWEN4_PF_* paths
of the environment; per layer, expert-set differences vs the fp32 reference routes at --pos (and over all positions),
plus the router-logit margin (8th vs 9th) of the fp32 reference at --pos. Writes logs/pos_routes_<tag>.json.
    python -u tests/debug_pos_routes.py --tag base [--pos 59]      (through tools/devjob.sh)"""
import argparse
import json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pos", type=int, default=59)
    a = ap.parse_args()
    g = torch.load("/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/short.pt", mmap=True)
    toks, dump = g["tokens"].tolist(), g["dump"]
    mesh = open_q4_mesh(50000000)
    try:
        W = Qwen4Weights(mesh).load_all(verbose=False)
        st = Qwen4State(mesh, W.cfg, num_blocks=16, max_blocks_per_user=8)
        st.page_table[0] = np.arange(8, 16)
        P = Qwen4Prefill(mesh, W, st)
        P.dbg = {}
        lg = P.prefill(toks, 0, 0, all_logits=True).float()
        ref = g["logits"].float()
        lp, lq = torch.log_softmax(ref.double(), -1), torch.log_softmax(lg.double(), -1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        rows = []
        for li in range(W.cfg.n_layers):
            dev = np.sort(P.dbg["moe_ids"][li], 1)
            fr = np.sort(dump[f"L{li}.router_ids"].numpy(), 1)
            diff_all = int((dev != fr).any(1).sum())
            p = a.pos
            nd = len(set(dev[p].tolist()) ^ set(fr[p].tolist())) // 2
            rl = dump[f"L{li}.router_logits"][p].float()
            top = torch.sort(torch.softmax(rl, -1), descending=True).values
            rows.append(dict(layer=li, flips_all=diff_all, pos_experts_differ=nd, margin=float(top[7] - top[8])))
        out = {"tag": a.tag, "pos": a.pos, "kl_pos": float(kl[a.pos]), "kl_mean": float(kl.mean()), "layers": rows}
        print(f"[{a.tag}] KL at {a.pos}: {out['kl_pos']:.3f}, mean {out['kl_mean']:.4f}", flush=True)
        print(" ".join(f"L{r['layer']}:{r['pos_experts_differ']}/{r['flips_all']}" for r in rows), flush=True)
        json.dump(out, open(os.path.join(MODEL, "logs", f"pos_routes_{a.tag}.json"), "w"), indent=1)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
