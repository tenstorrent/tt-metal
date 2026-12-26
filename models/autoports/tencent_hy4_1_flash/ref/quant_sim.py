# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Simulated block-float weights on the fp32 reference: KL and top-1 against the fp32 logits.

  python quant_sim.py --variants A,B,C,D,nofp8 --texts reason,code,agentic [--threads 8]
  python quant_sim.py --selftest

Weights only: activations, matmuls and the KV cache stay fp32, so this is the floor of what a weight format costs.
A block is 16 consecutive OUTPUT indices for one input index (device weights are [in, out], a face row has 16 outputs).
The shared exponent is the largest of the block; mantissas are rounded to nearest, ties to even, and clamped to the
largest code, as tt_metal's blockfloat_common.cpp does (bfp8: 7 magnitude bits, bfp4: 3).

Groups (rules are tried in order, first match wins):
  experts_gu, experts_down   routed experts' gate_up_proj / down_proj
  router, hc                 mlp.gate.weight, hyper-connection fn (hc_attn/hc_mlp/hc_head)
  attn_gate, o_proj          linear_gate, o_proj
  attn                       q_a, q_b, kv_a, kv_b
  indexer                    query / token key / head weight projections
  latent_proj, shared, dense routed_expert_down/up_proj, shared_experts, layer 0's MLP
  engram                     key_projs / value_proj weights
  lm_head
Everything else (norms, biases, sinks, scales, 128x128 key compressor, embeddings, engram rows) stays as stored.
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch

import gptq
import hy_ref
import metrics
from goldens import ROOT, Golden

GROUPS = [
    (r"experts\.gate_up_proj$", "experts_gu"),
    (r"mlp\.experts\.down_proj$", "experts_down"),
    (r"mlp\.gate\.weight$", "router"),
    (r"hc_(pre\.hc_|head_)fn$", "hc"),
    (r"linear_gate\.weight$", "attn_gate"),
    (r"self_attn\.o_proj\.weight$", "o_proj"),
    (r"self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj)\.weight$", "attn"),
    (r"(query_projection|token_key_projection|head_weight_projection)\.weight$", "indexer"),
    (r"routed_expert_(down|up)_proj\.weight$", "latent_proj"),
    (r"shared_experts\..*\.weight$", "shared"),
    (r"mlp\.(gate|up|down)_proj\.weight$", "dense"),
    (r"engram_layer\.(key_projs\.\d|value_proj)\.weight$", "engram"),
    (r"^lm_head\.weight$", "lm_head"),
]
ALL8 = {g: "bfp8" for _, g in GROUPS} | {"router": "bf16", "hc": "bf16"}
EXP4 = {"experts_gu": "bfp4", "experts_down": "bfp4"}
VARIANTS = {
    "A": ALL8 | EXP4,
    "B": ALL8 | {"experts_gu": "bfp4"},
    "C": ALL8,
    "D": ALL8 | EXP4 | {"attn_gate": "bfp4", "o_proj": "bfp4"},
    "E": EXP4,  # only the routed experts bfp4, all else fp32: their share of A
    "G": ALL8 | EXP4,  # as A, the experts' bfp4 codes from gptq.py instead of plain rounding
    "nofp8": {},  # fp32 weights without the engram fp8 round trip (config.json: engram_fp8_embedding false)
    "hashlen": {},  # fp32 weights, hash multipliers drawn from the lookup table's length instead of its range
}


def bfp(w, bits):
    """w [out, in]: 16 consecutive outputs share an exponent; `bits` magnitude bits (7 = bfp8, 3 = bfp4)."""
    O, I = w.shape
    assert O % 16 == 0, w.shape
    b = w.float().view(O // 16, 16, I)
    m = b.abs().amax(1, keepdim=True)
    e = (m.view(torch.int32) & 0x7F800000).view(torch.float32)  # 2^floor(log2 max), 0 for an all-zero block
    step = e * 2.0 ** (1 - bits)
    top = float(2**bits - 1)
    q = torch.where(step > 0, b / step, 0.0).round_().clamp_(-top, top)
    return (q * step).view(O, I)


def group(name):
    for pat, g in GROUPS:
        if re.search(pat, name):
            return g
    return None


class Quant:
    def __init__(self, plan):
        self.plan, self.memo = plan, {}

    def __call__(self, name, t):
        if name not in self.memo:
            self.memo[name] = self.plan.get(group(name))
        f = self.memo[name]
        if f is None:
            return t
        return t.to(torch.bfloat16) if f == "bf16" else bfp(t, {"bfp8": 7, "bfp4": 3}[f])


def selftest():
    """Against a scalar version of tt_metal's convert_u32_to_bfp."""
    import struct

    def one(x, shared, bits):
        u = struct.unpack("<I", struct.pack("<f", x))[0]
        man, exp, sg = u & 0x7FFFFF, (u >> 23) & 255, u >> 31
        if exp == 0:
            return 0.0
        man = ((1 << 23) | man) >> (shared - exp)
        sh = 24 - bits
        r, man = man & ((1 << sh) - 1), man >> sh
        tie = 1 << (sh - 1)
        man += r > tie or (r == tie and man & 1)
        man = min(man, (1 << bits) - 1)
        return (-1) ** sg * man * 2.0 ** (shared - 127 - bits + 1)

    torch.manual_seed(0)
    w = (torch.randn(32, 40) * torch.exp(torch.randn(32, 40))).bfloat16().float()
    w[:16, 3] = 0
    for bits in (7, 3):
        q = bfp(w, bits)
        for i in range(40):
            for o in range(0, 32, 16):
                blk = w[o : o + 16, i].tolist()
                sh = max((struct.unpack("<I", struct.pack("<f", x))[0] >> 23) & 255 for x in blk)
                want = [one(x, sh, bits) for x in blk]
                assert want == q[o : o + 16, i].tolist(), (bits, i, o)
        print("bits", bits, "ok, rel error", float((q - w).norm() / w.norm()))


def saved(g, v):
    """KL, top-1 and positions of a variant's saved results (with --upto the first rows only)."""
    z = np.load(f"{ROOT}/{g.text}/quant_{v}.npz")
    return z["kl"], z["top1"], g.logit_positions()[: len(z["kl"])]


def report(texts):
    """The table from the saved per-position results, for scored and for the assistant's target tokens."""
    gold = [Golden(t) for t in texts]
    for v in VARIANTS:
        for which in ("score_mask", "model_mask"):
            pool = []
            for g in gold:
                p = f"{ROOT}/{g.text}/quant_{v}.npz"
                if os.path.exists(p):
                    kl, top1, pos = saved(g, v)
                    m = metrics.target_mask(getattr(g, which), pos)
                    pool.append((g.text, kl[m], top1[m]))
            if len(pool) > 1:
                pool.append(("ALL", *(np.concatenate(x) for x in list(zip(*pool))[1:])))
            for t, kl, top1 in pool:
                print(json.dumps({"variant": v, "targets": which, "text": t, **metrics.summary(kl, top1)}))
            for a, b in ((0, 2048), (2048, 1 << 40)) if which == "model_mask" and len(pool) > 1 else ():
                far = [metrics.target_mask(g.model_mask, g.logit_positions()) for g in gold]
                far = np.concatenate([(lambda q: (q >= a) & (q < b))(g.logit_positions()[m]) for g, m in zip(gold, far)])
                _, kl, top1 = pool[-1]
                if len(far) == len(kl) and far.any():
                    print(json.dumps({"variant": v, "targets": which, "text": f"ALL at {a}-{b if b < 1 << 40 else ''}",
                                      **metrics.summary(kl[far], top1[far])}))  # fmt: skip


def compare(a, b, texts, block=64, big=1.0):
    """Saved results of two variants (a before, b after): KL and top-1 on the model's tokens and on all others per text, the gain with its
    standard error over blocks of `block` tokens, and every token whose KL went from under `big` / 2 to over `big`."""
    rng, sums = np.random.default_rng(0), {}
    for t in texts:
        g = Golden(t)
        za, zb = (dict(zip(("kl", "top1", "pos"), saved(g, v))) for v in (a, b))
        pos = min(za["pos"], zb["pos"], key=len)
        za, zb = ({k: x[: len(pos)] for k, x in z.items()} for z in (za, zb))
        mine = metrics.target_mask(g.model_mask, pos)
        for who, m in (("model", mine), ("other", ~mine)):
            if m.any():
                d = za["kl"][m] - zb["kl"][m]
                parts = [x for x in np.array_split(d, max(1, len(d) // block))]
                s, n = np.array([x.sum() for x in parts]), np.array([len(x) for x in parts])
                sums.setdefault(who, []).append((s, n, za["kl"][m], zb["kl"][m], za["top1"][m], zb["top1"][m]))
                line(t, who, *sums[who][-1], rng)
        new = np.flatnonzero((za["kl"] < big / 2) & (zb["kl"] > big))
        gone = int(((zb["kl"] < big / 2) & (za["kl"] > big)).sum())
        print(f"    KL newly above {big}: {len(new)}, no longer: {gone}", *(f"[{pos[i]} {'model' if mine[i] else 'other'} {za['kl'][i]:.2f} -> {zb['kl'][i]:.2f}]" for i in new[:12]))  # fmt: skip
    for who, rows in sums.items():
        if len(rows) > 1:
            line("ALL", who, *(np.concatenate(x) for x in zip(*rows)), rng)


def line(t, who, s, n, ka, kb, ta, tb, rng):
    i = rng.integers(0, len(s), (4000, len(s)))
    se = (s[i].sum(1) / n[i].sum(1)).std() if len(s) > 1 else float("nan")
    print(f"{t:16s} {who} tokens {len(ka):6d}  KL {ka.mean():.4f} -> {kb.mean():.4f}  gain {(ka - kb).mean():+.4f} +- {se:.4f}  p95 {np.quantile(ka, 0.95):.3f} -> "
          f"{np.quantile(kb, 0.95):.3f}  largest {ka.max():.2f} -> {kb.max():.2f}  top-1 {100 * ta.mean():.2f} -> {100 * tb.mean():.2f}")  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="A,B,C,D,nofp8")
    ap.add_argument("--texts", default="reason,code,agentic")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--upto", type=int, help="only the first N tokens of each text")
    ap.add_argument("--save", action="store_true", help="also the logits, <goldens>/<text>/quant_<variant>_logits.npy (483 KB per row)")
    ap.add_argument("--report", action="store_true", help="table from the saved results")
    ap.add_argument("--compare", metavar="A,G", help="two variants' saved results against each other, per text")
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare.split(","), a.texts.split(","))
    torch.set_num_threads(a.threads)
    gptq.THREADS = a.threads
    if a.report:
        return report(a.texts.split(","))
    if a.selftest:
        return selftest()
    gold = [Golden(t) for t in a.texts.split(",")]
    ck, cfg = hy_ref.Checkpoint(), hy_ref.load_cfg()
    runs = []
    for v in a.variants.split(","):
        ref = hy_ref.HyRef(ck, cfg, tf=Quant(VARIANTS[v]) if VARIANTS[v] else None, fp8=v != "nofp8",
                           eng_vocab=120818 if v == "hashlen" else None,
                           experts=gptq.Codes().expert if v == "G" else None)  # fmt: skip
        seqs = [hy_ref.Seq(g.tokens[: a.upto]) for g in gold]
        ref.embed(seqs)
        runs.append((v, ref, seqs))
    with torch.no_grad():
        for l in range(cfg.L):
            t0 = time.time()
            ahead = ck.prefetch(runs[0][1].layer_names(l))
            ahead.join()
            for _, ref, seqs in runs:
                ref.layer(l, seqs)
            ck.unmap()
            print(time.strftime("%H:%M:%S"), "layer", l, round(time.time() - t0, 1), "s", flush=True)
        for v, ref, seqs in runs:
            pool = []
            for g, sq in zip(gold, seqs):
                pos = g.logit_positions()
                pos = pos[pos < (a.upto or len(g.tokens))]
                while not os.path.exists(f"{g.dir}/logits.npy"):  # make_goldens.py may still be on its way
                    time.sleep(2)
                lg = ref.logits(ref.final(sq)[pos])
                kl, top1 = metrics.compare(g.logits()[: len(pos)], lg)
                m = metrics.target_mask(g.score_mask, pos)
                tg = np.append(g.tokens[1:], 0)[pos]
                loss = metrics.nll(lg, tg)[m].mean()
                np.savez(f"{ROOT}/{g.text}/quant_{v}.npz", kl=kl, top1=top1)
                if a.save:
                    np.save(f"{ROOT}/{g.text}/quant_{v}_logits.npy", lg.numpy())
                pool.append((kl[m], top1[m]))
                print(json.dumps({"variant": v, "text": g.text, "nll": round(float(loss), 4),
                                  **metrics.summary(kl[m], top1[m])}), flush=True)  # fmt: skip
            kl, top1 = (np.concatenate(x) for x in zip(*pool))
            print(json.dumps({"variant": v, "text": "ALL scored", **metrics.summary(kl, top1)}), flush=True)


if __name__ == "__main__":
    main()
