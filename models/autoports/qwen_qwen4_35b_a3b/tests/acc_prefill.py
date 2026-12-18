#!/usr/bin/env python3
"""Prefill accuracy on the long accuracy text (cache/qwen4_goldens/acc_text.pt: 1607 chat tokens with fp32 logits
of every position), a steadier statistic than test_prefill's 154 tokens, where one or two chaotic positions move the
mean by 0.05. Prefill paths are chosen by the QWEN4_PF_* environment of the process.

One-shot prefill of all tokens (all logits) and a resumed prefill split at --split: KL(ref || dev) and top-1 per
host_acc_study.all_stats (headline excludes tool-output targets), plus resumed vs one-shot.
    python -u tests/acc_prefill.py --tag <name> [--split 800]      (through tools/devjob.sh)"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, os.path.join(MODEL, "tt"))
sys.path.insert(0, MODEL)
sys.path.insert(0, HERE)

from host_acc_study import all_stats  # noqa: E402
from prefill import Qwen4Prefill, Qwen4State  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import Qwen4Weights  # noqa: E402

import ttnn  # noqa: E402

GD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens"


def per_pos(ref, lg):
    kl, agree = [], []
    for s in range(0, ref.shape[0], 128):
        lp = torch.log_softmax(ref[s : s + 128].double(), -1)
        lq = torch.log_softmax(lg[s : s + 128].double(), -1)
        kl.append((lp.exp() * (lp - lq)).sum(-1))
        agree.append(ref[s : s + 128].argmax(-1) == lg[s : s + 128].argmax(-1))
    return torch.cat(kl).float(), torch.cat(agree)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", type=int, default=800)
    a = ap.parse_args()
    g = torch.load(f"{GD}/acc_text.pt", mmap=True)
    toks, role, section, ref = g["tokens"].tolist(), g["role"], g["section"], g["logits"]
    env = {k: v for k, v in os.environ.items() if k.startswith("QWEN4_PF")}
    mesh = open_q4_mesh(50000000)
    try:
        W = Qwen4Weights(mesh).load_all(verbose=False)
        st = Qwen4State(mesh, W.cfg, num_blocks=80, max_blocks_per_user=32)
        rng = np.random.default_rng(0)
        for s in range(2):
            st.page_table[s] = 8 + s * 32 + rng.permutation(32)
        P = Qwen4Prefill(mesh, W, st)
        t0 = time.time()
        one = P.prefill(toks, 0, 0, all_logits=True).float()
        t1 = time.time() - t0
        a1 = P.prefill(toks[: a.split], 1, 0, all_logits=True).float()
        a2 = P.prefill(toks[a.split :], 1, a.split, all_logits=True).float()
        res_l = torch.cat([a1, a2], 0)
        out = {"tag": a.tag, "env": env, "T": len(toks), "split": a.split, "oneshot_s": t1}
        kl, ag = per_pos(ref, one)
        out["oneshot_vs_fp32"] = all_stats(kl, ag, role, section)
        kl2, ag2 = per_pos(ref, res_l)
        out["resumed_vs_fp32"] = all_stats(kl2, ag2, role, section)
        kl3, ag3 = per_pos(one, res_l)
        out["resumed_vs_oneshot"] = all_stats(kl3, ag3, role, section)
        out["kl_pos_oneshot"] = [round(float(x), 4) for x in kl]
        for k in ("oneshot_vs_fp32", "resumed_vs_fp32", "resumed_vs_oneshot"):
            print(
                f"[{a.tag}] {k}: headline {json.dumps(out[k]['headline'])} assistant "
                f"{json.dumps(out[k]['assistant'])}",
                flush=True,
            )
        os.makedirs(os.path.join(MODEL, "logs", "acc_prefill"), exist_ok=True)
        json.dump(out, open(os.path.join(MODEL, "logs", "acc_prefill", f"{a.tag}.json"), "w"), indent=1)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
