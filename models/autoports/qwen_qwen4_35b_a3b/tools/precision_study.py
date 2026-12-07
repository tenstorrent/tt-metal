# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Weight-precision study on CPU: the fp32 reference with block-float-emulated weights per weight class, against the
unquantized fp32 run, teacher-forced on one text (KL mean/p95, top-1). Layer-major: every variant shares each layer's
weight load. Run with the reference venv:
  /home/ubuntu/bringup/ref_env/bin/python -m models.autoports.qwen_qwen4_35b_a3b.tools.precision_study --n 512
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from models.autoports.qwen_qwen4_35b_a3b.reference import model as M
from models.autoports.qwen_qwen4_35b_a3b.reference.golden import golden_text_ids
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tools.blockfloat import quant_linear_weight, quantize_rows16

FINE = ["gr", "gdn_qkvz", "gdn_ab", "gdn_out", "qsa", "indexer", "shared", "expert", "ple", "head"]


def fine_class(k):
    if "hyper_connection" in k and ("input_mix" in k or "block_inject" in k):
        return "gr"
    if k.startswith("mlp.experts."):
        return "expert"
    if k.startswith("mlp.shared_expert"):
        return "shared"
    if k in ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"):
        return "gdn_qkvz"
    if k in ("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"):
        return "gdn_ab"
    if k == "linear_attn.out_proj.weight":
        return "gdn_out"
    if k.startswith("self_attn.indexer.") and k.endswith("_proj.weight"):
        return "indexer"
    if k.startswith("self_attn.") and k.endswith("_proj.weight"):
        return "qsa"
    if k.startswith("ple.") and k.endswith("_proj.weight"):
        return "ple"
    return None


for _c in FINE:
    globals().setdefault("_ONLY", {})[f"only_{_c}"] = _c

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
    # GDN in_proj_{qkv,z,a,b}.weight do not end in "_proj.weight": matched explicitly (they are bf8 dense on device;
    # before this fix every v1 emulation left them at fp32)
    if k.endswith("_proj.weight") or k.endswith("shared_expert_gate.weight") or fine_class(k) in ("gdn_qkvz", "gdn_ab"):
        return "dense"
    return None


def quant_layer(W, v):
    out = {}
    for k, t in W.items():
        if v.get("all") == "bf16":  # w_bf16_all: every floating tensor (norms, A_log, dt_bias, conv, router too)
            out[k] = t.to(torch.bfloat16).float() if t.is_floating_point() else t
            continue
        if fine_class(k) in v.get("bf16_fine", ()):  # these fine classes kept at bf16 on top of the variant
            out[k] = t.to(torch.bfloat16).float()
            continue
        c = wclass(k)
        if "only" in v:
            c = "x" if fine_class(k) == v["only"] else None
            v = dict(v, x=v["fmt"])
        if c is None or v[c] == "fp32":
            out[k] = t
        elif v[c] == "bf16":  # round to bf16 (was left at fp32 before: "GR bf16" was never emulated)
            out[k] = t.to(torch.bfloat16).float()
        elif str(v.get(c, "")).startswith("noise"):
            g = torch.Generator().manual_seed(0)
            out[k] = t * (1 + float(v[c][5:]) * torch.randn(t.shape, generator=g))
        elif t.dim() == 3:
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


for _n, _c in _ONLY.items():
    VARIANTS[_n] = dict(only=_c, fmt="bf8", head="bf8" if _c == "head" else "fp32")


VARIANTS["noise_shared_2e-3"] = dict(only="shared", fmt="noise2e-3", head="fp32")
VARIANTS["noise_shared_2e-5"] = dict(only="shared", fmt="noise2e-5", head="fp32")
VARIANTS["noise_shared_0"] = dict(only="shared", fmt="noise0", head="fp32")
VARIANTS["w_bf16_all"] = dict(all="bf16", head="bf16")
VARIANTS["same"] = dict(only="none", fmt="bf16", head="fp32")
# PLE n-gram table rows in bf8 (16 values along the 128-dim share an exponent), alone and on top of v1
VARIANTS["ple_tab8"] = dict(only="none", fmt="bf16", head="fp32", ple_tab="bf8")
VARIANTS["v1_ple_tab8"] = dict(VARIANTS["dense8_exp8_gr16"], ple_tab="bf8")
# dtypes study (doc/AB_dtypes.md): GR bf8 with the bf8 table, and bf4 routed experts on top of both
VARIANTS["v1_ple_tab8_gr8"] = dict(VARIANTS["dense8_exp8_gr8"], ple_tab="bf8")
VARIANTS["v1_ple_tab8_gr8_exp4"] = dict(VARIANTS["dense8_exp4_gr8"], ple_tab="bf8")
# v1 with the GDN in_proj (qkvz + a/b) at bf16: the GDN recurrence's sensitivity to in_proj rounding over long prompts
VARIANTS["v1_gdnin16"] = dict(VARIANTS["dense8_exp8_gr16"], bf16_fine=("gdn_qkvz", "gdn_ab"))


class QuantTable:
    """NgramTable whose looked-up rows are rounded as a bf8 table would store them (per-row, so == quantizing it)."""

    def __init__(self, table, fmt):
        self.t, self.bits = table, {"bf8": 7, "bf4": 3}[fmt]

    def lookup(self, idx):
        return quantize_rows16(self.t.lookup(idx), self.bits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--text", default="golden", help="golden | reasoning | code (/home/ubuntu/bringup/ref/accuracy)")
    ap.add_argument("--save-ref", default=None, help="save fp32 logits [n, vocab] here (for the HF bf16 comparison)")
    ap.add_argument("--out", default="/home/ubuntu/bringup/ref/precision_study.json")
    ap.add_argument(
        "--save-logits",
        default=None,
        help="dir: each variant's logits as <dir>/<text>_<variant>.pt in "
        "the accuracy scorer's TT format (reference/accuracy/score.py: per-bucket / category vs the stored "
        "fp32 reference); --n 0 = the whole text",
    )
    ap.add_argument(
        "--phase",
        default="all",
        choices=["all", "prompt", "resume"],
        help="--text long / long2 / long3 / long131 (8192-token chunks as make_reference; logits only at the reference's stored "
        "positions): prompt = run the 32768-token prompt and keep each layer's state per variant in "
        "<save-logits>/<text>_prompt_state/; resume = extend those states over the rest of the text",
    )
    ap.add_argument(
        "--no-fp32",
        action="store_true",
        help="skip the fp32 stream (with --save-logits: score against " "the stored reference instead)",
    )
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    names = ([] if a.no_fp32 else ["fp32"]) + a.variants.split(",")
    cfg = M.Cfg()
    ckpt = Checkpoint()
    table = ckpt.ngram_table()
    head = M.Head(cfg, ckpt)
    long_ = a.text in ("long", "long2", "long3", "long131")
    assert long_ or a.phase == "all"
    P0, chunk, keep = 0, 1 << 30, None
    if long_:
        from models.autoports.qwen_qwen4_35b_a3b.reference import texts
        from models.autoports.qwen_qwen4_35b_a3b.reference.accuracy import make_reference as MR

        assert a.save_logits and a.no_fp32, "long texts: --save-logits DIR --no-fp32 (scored vs the stored reference)"
        sdir = f"{a.save_logits}/{a.text}_prompt_state"
        chunk = 8192
        if a.phase == "prompt":
            P = MR.LONG_SPEC[a.text][0]
            ids = (texts.long2_prompt(P)[0] if a.text == "long2" else texts.long3_prompt(P)[0] if a.text == "long3"
                   else texts.long131_prompt(P)[0] if a.text == "long131" else texts.long_chat(P, 0)[0])  # fmt: skip
            ids = torch.tensor(ids)
            keep = torch.cat([MR.long_early(a.text), torch.tensor([P - 1])])
            os.makedirs(sdir, exist_ok=True)
        else:
            ids, _, keep, _ = MR.case_tokens(a.text)
        if a.phase == "resume":
            pre = torch.load(f"{sdir}/prompt.pt")
            P0 = len(pre["prompt_ids"])
            assert torch.equal(ids[:P0], pre["prompt_ids"]) and torch.equal(keep[keep < P0], pre["positions"])
    elif a.text == "golden":
        ids = golden_text_ids(a.n)
    else:
        ids = torch.load(f"/home/ubuntu/bringup/ref/accuracy/{a.text}.pt", mmap=True)["token_ids"]
        ids = (ids[: a.n] if a.n else ids).long().clone()
    streams = {n: head.embed_stream(ids[P0:]) for n in names}
    tables = {
        n: QuantTable(table, VARIANTS[n]["ple_tab"]) if VARIANTS.get(n, {}).get("ple_tab") else table for n in names
    }
    states = {n: [{} for _ in range(cfg.num_layers)] for n in names}
    t0 = time.time()
    for L in range(cfg.num_layers):
        W = ckpt.layer(L)
        for n in names:
            Wn = W if n == "fp32" else quant_layer(W, VARIANTS[n])
            st = torch.load(f"{sdir}/{n}_L{L}.pt") if a.phase == "resume" else states[n][L]
            outs = []
            for s in range(P0, len(ids), chunk):
                e = min(len(ids), s + chunk)
                outs.append(M.run_layer(cfg, L, Wn, streams[n][s - P0 : e - P0], ids[s:e], s, st, tables[n]))
            streams[n] = torch.cat(outs)
            if a.phase == "prompt":
                torch.save(st, f"{sdir}/{n}_L{L}.pt")
            if long_:  # the state is on disk (prompt) or no longer needed
                states[n][L] = None
        print(f"layer {L} {time.time()-t0:.0f}s", flush=True)
    res = {}
    lm = head.lm_head
    ref = None if a.no_fp32 else head.logits(streams["fp32"])
    if a.save_ref and ref is not None:
        torch.save(dict(ids=ids, logits=ref), a.save_ref)
    for n in names[0 if a.no_fp32 else 1 :]:
        hw = head.lm_head
        hf_ = VARIANTS[n]["head"]
        head.lm_head = (
            lm if hf_ == "fp32" else lm.to(torch.bfloat16).float() if hf_ == "bf16" else quant_linear_weight(lm, hf_)
        )
        if keep is None:
            lg = head.logits(streams[n])
        else:
            mine = keep[keep >= P0]
            lg = torch.cat([head.logits(streams[n][mine[i : i + 512] - P0]) for i in range(0, len(mine), 512)])
        head.lm_head = hw
        if a.phase == "prompt":
            torch.save(dict(prompt_ids=ids, positions=keep, **{n: lg}), f"{sdir}/prompt_{n}.pt")
            if not os.path.exists(f"{sdir}/prompt.pt"):
                torch.save(dict(prompt_ids=ids, positions=keep), f"{sdir}/prompt.pt")
            print(f"{n}: prompt state + {len(keep)} prompt-position logits in {sdir}", flush=True)
            continue
        if a.phase == "resume":
            lg = torch.cat([torch.load(f"{sdir}/prompt_{n}.pt")[n], lg])
        if a.save_logits:
            os.makedirs(a.save_logits, exist_ok=True)
            torch.save(dict(positions=torch.arange(len(ids)) if keep is None else keep, logits=lg.to(torch.float16),
                            token_ids=ids), f"{a.save_logits}/{a.text}_{n}.pt")  # fmt: skip
        if ref is not None:
            res[n] = kl_stats(ref[16:], lg[16:])
            print(n, res[n], flush=True)
    print("total layer-major time", time.time() - t0, "s for", len(names), "streams", flush=True)
    res["_time_s"] = time.time() - t0
    json.dump(dict(n=a.n, text=a.text, results=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
