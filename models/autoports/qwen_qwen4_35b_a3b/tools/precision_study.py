# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Weight-precision study on CPU: the fp32 reference with block-float-emulated weights per weight class, against the
unquantized fp32 run, teacher-forced on one text (KL mean/p95, top-1). Layer-major: every variant shares each layer's
weight load. Run with the reference venv:
  /home/ubuntu/bringup/ref_env/bin/python -m models.autoports.qwen_qwen4_35b_a3b.tools.precision_study --n 512
"""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from models.autoports.qwen_qwen4_35b_a3b.reference import model as M
from models.autoports.qwen_qwen4_35b_a3b.reference.golden import golden_text_ids
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tools.blockfloat import quant_linear_weight

VARIANTS = {
    "dense8_exp8_gr16": dict(dense="bf8", expert="bf8", gr="bf16", head="bf8"),
    "dense8_exp8_gr8": dict(dense="bf8", expert="bf8", gr="bf8", head="bf8"),
    "dense8_exp4_gr16": dict(dense="bf8", expert="bf4", gr="bf16", head="bf8"),
    "dense8_exp4_gr8": dict(dense="bf8", expert="bf4", gr="bf8", head="bf8"),
}


def wclass(k):
    if "hyper_connection" in k and ("input_mix" in k or "block_inject" in k):
        return "gr"
    if k.startswith("mlp.experts."):
        return "expert"
    if k == "mlp.gate.weight" or k.endswith("norm.weight") or "A_log" in k or "dt_bias" in k or "conv1d" in k:
        return None
    if "ple_embedding" in k:
        return None
    if k.endswith("_proj.weight") or k.endswith("shared_expert_gate.weight"):
        return "dense"
    return None


def quant_layer(W, v):
    out = {}
    for k, t in W.items():
        c = wclass(k)
        if c is None or v[c] in ("bf16", "fp32"):
            out[k] = t
        elif c == "expert":
            out[k] = torch.stack([quant_linear_weight(t[e], v[c]) for e in range(t.shape[0])])
        else:
            out[k] = quant_linear_weight(t, v[c])
    return out


def kl_stats(ref_logits, logits):
    lp = F.log_softmax(ref_logits.float(), -1)
    lq = F.log_softmax(logits.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top1 = (ref_logits.argmax(-1) == logits.argmax(-1)).float()
    return dict(kl_mean=kl.mean().item(), kl_p95=torch.quantile(kl, 0.95).item(), top1=top1.mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", default="/home/ubuntu/bringup/ref/precision_study.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    names = ["fp32"] + a.variants.split(",")
    cfg = M.Cfg()
    ckpt = Checkpoint()
    table = ckpt.ngram_table()
    head = M.Head(cfg, ckpt)
    ids = golden_text_ids(a.n)
    streams = {n: head.embed_stream(ids) for n in names}
    states = {n: [{} for _ in range(cfg.num_layers)] for n in names}
    t0 = time.time()
    for L in range(cfg.num_layers):
        W = ckpt.layer(L)
        for n in names:
            Wn = W if n == "fp32" else quant_layer(W, VARIANTS[n])
            streams[n] = M.run_layer(cfg, L, Wn, streams[n], ids, 0, states[n][L], table)
        print(f"layer {L} {time.time()-t0:.0f}s", flush=True)
    res = {}
    lm = head.lm_head
    ref = head.logits(streams["fp32"])
    for n in names[1:]:
        hw = head.lm_head
        head.lm_head = quant_linear_weight(lm, VARIANTS[n]["head"])
        lg = head.logits(streams[n])
        head.lm_head = hw
        res[n] = kl_stats(ref[16:], lg[16:])
        print(n, res[n], flush=True)
    json.dump(dict(n=a.n, results=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
