"""Tie-aware end-to-end reference (run with ref_env: /home/ubuntu/bringup/ref_env/bin/python -m
models.autoports.qwen_qwen4_35b_a3b.tests.tie_ref DEV.pt [--json out]).

DEV.pt (test_decode_stack --tie-e2e): the device's top-8 experts of every (layer, step), the stream entering every
layer and its head logits per step. A flip is judged on the DEVICE's input (coordinator decision): the fp32 router on
the device's stream entering the layer (through the fp32 attention half, reference state) must have the device's
choice within TIE_BOUND, so the bound covers the router's own error and upstream drift is carried by the reference.
The fp32 reference (reference/model.py, from the golden's cache_after_prefill, layer-major) is re-run; where the
device's experts differ from the reference's top-8 it follows the device's routing iff the swapped pair is a near-tie
in the reference's own router logits (gap < TIE_BOUND = 2 x 0.0095, the router-logit error bound of test_mk_moe; the
layer test's rule). Any other mismatch is REJECTED (fails). Gates against that reference: logits pcc > min_pcc at every
step, top-1 equal at every step, KL(ref || dev) mean < 0.01. Every accepted flip is listed (layer, step, gap)."""

from __future__ import annotations

import argparse
import copy
import json
import sys

import torch
import torch.nn.functional as F

from models.autoports.qwen_qwen4_35b_a3b.reference import model as RM
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint

TIE_BOUND = 2 * 0.0095
KL_MAX = 0.01


def _row0(x):
    """the stream entering a layer: [8192] (older dumps) or [B, 8192] (row 0)"""
    return x if x.dim() == 1 else x[0]


def metrics(dev, ref):
    dev, ref = dev.double().flatten(), ref.double().flatten()
    err = (dev - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([dev, ref]))[0, 1].item()
    gain = (dev @ ref / (ref @ ref)).item()
    return err, pcc, gain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dev")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    d = torch.load(a.dev)
    gdir, P, T, B, dev_ids, dev_logits = d["gdir"], d["P"], d["T"], d["B"], d["ids"], d["logits"]
    dev_in = d.get("stream_in", {})
    idx = json.load(open(f"{gdir}/index.json"))
    fin = torch.load(f"{gdir}/final.pt")
    ck = Checkpoint()
    cfg = RM.Cfg()
    table = ck.ngram_table()
    head = RM.Head(cfg, ck)
    tid = torch.tensor(idx["token_ids"])
    stream = head.embed_stream(tid[P : P + T])
    flips, rejected = [], []
    orig_moe = RM.moe
    cur = {}

    def moe_follow(cfg_, x, W, rec=None):
        L, t = cur["L"], cur["t"]
        logits = F.linear(x, W["mlp.gate.weight"])
        probs = F.softmax(logits, dtype=torch.float, dim=-1)
        ref_i = torch.topk(probs, cfg_.top_k, dim=-1)[1][0]
        dv = dev_ids[(L, t)]
        if any(set(dv[r].tolist()) != set(dv[0].tolist()) for r in range(dv.shape[0])):
            rejected.append(dict(layer=L, step=t, why="device rows chose different experts"))
        G = set(ref_i.tolist()) - set(dv[0].tolist())
        D = set(dv[0].tolist()) - set(ref_i.tolist())
        if not G:
            return orig_moe(cfg_, x, W, rec)
        lg = logits[0].double()
        gap = max(float(lg[g]) for g in G) - min(float(lg[e]) for e in D)
        # the same router in fp32 on the DEVICE's input to this layer (its stream entering layer L, through the fp32
        # attention half from the reference state): separates the router's own error (the bound) from upstream drift
        dgap = None
        if cur.get("dev_lg") is not None:
            dl = cur["dev_lg"].double()
            di = set(torch.topk(dl, cfg_.top_k)[1].tolist())
            G2, D2 = di - set(dv[0].tolist()), set(dv[0].tolist()) - di
            dgap = 0.0 if not G2 else max(float(dl[g]) for g in G2) - min(float(dl[e]) for e in D2)
        rec_ = dict(layer=L, step=t, ref_only=sorted(G), dev_only=sorted(D), gap=gap, dev_input_gap=dgap)
        judge = dgap if dgap is not None else gap
        (flips if judge < TIE_BOUND else rejected).append(rec_)
        # follow the device's routing: fp32 experts, the reference's router probabilities over the device's ids
        p = "mlp."
        se = p + "shared_expert."
        shared = F.linear(F.silu(F.linear(x, W[se + "gate_proj.weight"])) * F.linear(x, W[se + "up_proj.weight"]),
                          W[se + "down_proj.weight"])  # fmt: skip
        ids_f = dv[0]
        w = probs[0, ids_f]
        if cfg_.norm_topk:
            w = w / w.sum()
        gu, dn = W[p + "experts.gate_up_proj"], W[p + "experts.down_proj"]
        routed = torch.zeros_like(x)
        for e, we in zip(ids_f.tolist(), w):
            g_, u_ = F.linear(x, gu[e]).chunk(2, dim=-1)
            routed += F.linear(F.silu(g_) * u_, dn[e]) * we
        sg = torch.sigmoid(F.linear(x, W[p + "shared_expert_gate.weight"]))
        return routed + sg * shared

    RM.moe = moe_follow
    try:
        for L in range(cfg.num_layers):
            W = ck.layer(L)
            c = torch.load(f"{gdir}/cache_after_prefill/layer_{L:02d}.pt")
            s_ = {}
            if "gdn.conv_state" in c:
                s_["gdn"] = dict(conv=c["gdn.conv_state"].clone(), rec=c["gdn.rec_state"].clone())
            if "qsa.k" in c:
                s_["qsa"] = dict(k=c["qsa.k"].clone(), v=c["qsa.v"].clone(), ckeys=c["qsa.idx_ckeys"].clone(),
                                 tail=c["qsa.idx_tail_raw"].clone())  # fmt: skip
            if "ple.conv_state" in c:
                s_["ple"] = dict(ctx=c["ple.ngram_ctx"].clone(), conv=c["ple.conv_state"].clone())
            outs = []
            for t in range(T):
                cur.update(L=L, t=t, dev_lg=None)
                if (L, t) in dev_in:  # fp32 router logits on the device's input (state copied: not advanced)
                    cap = {}

                    def moe_cap(cfg_, x, W_, rec=None, cap=cap):
                        cap["lg"] = F.linear(x, W_["mlp.gate.weight"])[0]
                        return torch.zeros_like(x)

                    RM.moe = moe_cap
                    RM.run_layer(cfg, L, W, _row0(dev_in[(L, t)])[None].float(), tid[P + t : P + t + 1], P + t,
                                 copy.deepcopy(s_), table, score_rows=[0])  # fmt: skip
                    RM.moe = moe_follow
                    cur["dev_lg"] = cap["lg"]
                outs.append(RM.run_layer(cfg, L, W, stream[t : t + 1], tid[P + t : P + t + 1], P + t, s_, table,
                                         score_rows=[0]))  # fmt: skip
            stream = torch.cat(outs)
            del W
    finally:
        RM.moe = orig_moe
    ref_logits = head.logits(stream)
    ok = not rejected
    kls, steps = [], []
    for t in range(T):
        out, gl = dev_logits[t].float(), ref_logits[t]
        m = metrics(out, gl[None].expand(B, -1))
        lp = torch.log_softmax(gl.double(), -1)
        kl = max(float((lp.exp() * (lp - torch.log_softmax(out[u].double(), -1))).sum()) for u in range(B))
        kls.append(kl)
        top1 = all(int(out[u].argmax()) == int(gl.argmax()) for u in range(B))
        g_pcc = metrics(ref_logits[t], fin["logits"][t + 1])[1]
        ok &= m[1] > d["min_pcc"] and top1
        steps.append(dict(step=t, pcc=m[1], gain=m[2], kl=kl, top1=top1, ref_vs_golden_pcc=g_pcc))
        print(f"t={t} tie-aware: logits pcc {m[1]:.6f} gain {m[2]:.5f} KL {kl:.4g} top1 {'=' if top1 else '!='} "
              f"ref {int(gl.argmax())} (golden {int(fin['logits'][t + 1].argmax())}; ref vs golden pcc {g_pcc:.6f})",
              flush=True)  # fmt: skip
    ok &= sum(kls) / T < KL_MAX
    for f in flips:
        dg = "n/a" if f["dev_input_gap"] is None else f"{f['dev_input_gap']:.4g}"
        print(f"  accepted near-tie flip: layer {f['layer']} step {f['step']} ref-only {f['ref_only']} device-only "
              f"{f['dev_only']} gap on the device's input {dg} < {TIE_BOUND:.4g} (on the reference's {f['gap']:.4g})",
              flush=True)  # fmt: skip
    for f in rejected:
        print(f"  REJECTED: {f}", flush=True)
    print(f"tie-aware e2e: {len(flips)} accepted flips, {len(rejected)} rejected; KL mean {sum(kls) / T:.4g}; "
          f"{'PASS' if ok else 'FAIL'}", flush=True)  # fmt: skip
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(ok=bool(ok), flips=flips, rejected=rejected, steps=steps, kl_mean=sum(kls) / T), f, indent=1)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
