#!/usr/bin/env python3
"""Prefill accuracy on the long accuracy text (cache/qwen4_goldens/acc_text.pt: 1607 chat tokens with fp32 logits
of every position), a steadier statistic than test_prefill's 154 tokens, where one or two chaotic positions move the
mean by 0.05. Prefill paths are chosen by the QWEN4_PF_* environment of the process.

One-shot prefill of all tokens (all logits) and a resumed prefill split at --split: KL(ref || dev) and top-1 per
host_acc_study.all_stats (headline excludes tool-output targets), plus resumed vs one-shot.
    python -u tests/acc_prefill.py --tag <name> [--split 800]      (through tools/devjob.sh)
--text swe4096: the first 4096 tokens of the swe_long agentic trajectory (cache/qwen4_goldens/swe4096.json; fp32
  reference: reference/ref_logits.py short -> swe4096_ref/swe4096.pt, top-256 log-probs per position).
--prefix: the same text after one extra leading token (198, a newline), with its own fp32 reference (<name>_p1):
  every position moves by one; the scored targets are the same tokens.
With a top-256 reference, KL is sum over the reference's top-256 of p (log p - log q) (the tail is left out); every
run also reports this top-256 KL (headline_k256) so texts and runs compare on one measure."""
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


def kl_topk(ids, lp_ref, lg):
    """KL over the reference's top-k: ids/lp_ref [T, K]; lg [T, V] device logits."""
    kl = []
    for s in range(0, lg.shape[0], 128):
        lq = torch.log_softmax(lg[s : s + 128].double(), -1).gather(-1, ids[s : s + 128].long())
        lp = lp_ref[s : s + 128].double()
        kl.append((lp.exp() * (lp - lq)).sum(-1))
    return torch.cat(kl).float()


def load_text(name, prefix):
    """tokens, role, section, ref: ('full', logits [T, V]) or ('topk', ids [T, K], logprobs [T, K], argmax [T])."""
    sfx = "_p1" if prefix else ""
    if name == "acc" and not prefix:
        g = torch.load(f"{GD}/acc_text.pt", mmap=True)
        return g["tokens"].tolist(), g["role"], g["section"], ("full", g["logits"])
    if name == "acc":
        g = torch.load(f"{GD}/acc_text.pt", mmap=True)
        toks, role, section = g["tokens"].tolist(), g["role"], g["section"]
    else:
        import json as _json  # noqa: PLC0415

        d = _json.load(open(f"{GD}/{name}.json"))
        toks, role = d["tokens"], torch.tensor(d["role"])
        section = torch.full_like(role, 2)
    if prefix:
        toks = [198] + toks
        role = torch.cat([torch.tensor([-1]), role])
        section = torch.cat([torch.tensor([-1]), section])
    r = torch.load(f"{GD}/{name}{sfx}_ref/{name}{sfx}.pt")
    assert r["tokens"].tolist() == toks, "reference tokens differ"
    return toks, role, section, ("topk", r["topk_ids"], r["topk_logprobs"], r["argmax"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", type=int, default=800)
    ap.add_argument("--text", default="acc", choices=["acc", "swe4096"])
    ap.add_argument("--prefix", action="store_true")
    a = ap.parse_args()
    toks, role, section, refd = load_text(a.text, a.prefix)
    if refd[0] == "full":
        ref = refd[1]
        lp = torch.log_softmax(ref.float(), -1)
        lpk, idk = lp.topk(256, -1)
        refk = (idk, lpk, ref.argmax(-1))
    else:
        ref = None
        refk = refd[1:]
    if a.prefix:
        a.split += 1
    env = {k: v for k, v in os.environ.items() if k.startswith("QWEN4_PF")}
    mesh = open_q4_mesh(50000000)
    try:
        W = Qwen4Weights(mesh).load_all(verbose=False)
        mb = max(32, -(-len(toks) // 64))  # 32 for acc_text (unchanged), 65 for swe4096 + prefix
        st = Qwen4State(mesh, W.cfg, num_blocks=2 * mb + 16, max_blocks_per_user=mb)
        rng = np.random.default_rng(0)
        for s in range(2):
            st.page_table[s] = 8 + s * mb + rng.permutation(mb)
        P = Qwen4Prefill(mesh, W, st)
        t0 = time.time()
        one = P.prefill(toks, 0, 0, all_logits=True).float()
        t1 = time.time() - t0
        a1 = P.prefill(toks[: a.split], 1, 0, all_logits=True).float()
        a2 = P.prefill(toks[a.split :], 1, a.split, all_logits=True).float()
        res_l = torch.cat([a1, a2], 0)
        out = {
            "tag": a.tag,
            "env": env,
            "T": len(toks),
            "split": a.split,
            "oneshot_s": t1,
            "text": a.text,
            "prefix": a.prefix,
        }
        ids_k, lp_k, am = refk
        for nm, lg in (("oneshot", one), ("resumed", res_l)):
            kk = kl_topk(ids_k, lp_k, lg)
            agk = am.long() == lg.argmax(-1)
            out[f"{nm}_vs_fp32_k256"] = all_stats(kk, agk, role, section)
            if ref is not None:
                kl_, ag_ = per_pos(ref, lg)
                out[f"{nm}_vs_fp32"] = all_stats(kl_, ag_, role, section)
            else:
                out[f"{nm}_vs_fp32"] = out[f"{nm}_vs_fp32_k256"]
            if nm == "oneshot":
                kl = out_kl = kk if ref is None else kl_
        kl = out_kl
        kl3, ag3 = per_pos(one, res_l)
        out["resumed_vs_oneshot"] = all_stats(kl3, ag3, role, section)
        out["kl_pos_oneshot"] = [round(float(x), 4) for x in kl]
        for k in (
            "oneshot_vs_fp32",
            "resumed_vs_fp32",
            "oneshot_vs_fp32_k256",
            "resumed_vs_fp32_k256",
            "resumed_vs_oneshot",
        ):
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
