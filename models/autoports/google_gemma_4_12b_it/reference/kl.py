#!/usr/bin/env python
"""KL(fp32 || TT) and top-1 agreement per position bucket.  No ttnn, CPU only.

Usage
  python kl.py --ref REF.pt --tt TT.pt [--json out.json]
  python kl.py --selfcheck REF.pt          # REF vs itself must give KL 0 (plus a synthetic-noise sanity check)

REF.pt is produced by fp32_ref.py score (dict: positions, logprobs fp16 [n,V] log-softmax, top1, scoreable_positions, ...).
TT.pt is a torch-saved dict in the same format: `positions` int64 [n] and either
    `logprobs` [n,V] (log-softmax, any float dtype)          or
    `logits`   [n,V] (the model's final, softcapped logits; any float dtype - log-softmax is taken in fp32 here).
Optional `top1` is ignored: top-1 is the argmax of the TT distribution.
Statistics are restricted to positions present in both files and scoreable in REF (`scoreable_positions`).
Position p = input index p, distribution of token p+1.  Buckets (by p): [0,512) [512,4K) [4K,8K) [8K,16K) [16K,32K) [32K,inf)
("long": the positions around 32768).  KL per position is sum_v p_ref (log p_ref - log p_tt) in float64 on renormalised p_ref.
"""
import argparse
import json

import torch

EDGES = [0, 512, 4096, 8192, 16384, 32768, 1 << 60]
LABELS = ["[0,512)", "[512,4K)", "[4K,8K)", "[8K,16K)", "[16K,32K)", "long [32K,..)"]


def _logp(t):
    """log-softmax with a float64 normaliser (an fp32 sum over 262144 terms is only good to ~1e-5)."""
    t = t.double()
    return t - torch.logsumexp(t, dim=-1, keepdim=True)


def per_position(ref_lp, tt, block=64):
    """ref_lp [n,V] (log-softmax, fp16/fp32), tt: dict with logprobs|logits [n,V]. Returns kl [n] float64, top1 agree [n] bool, tt_target?"""
    n = ref_lp.shape[0]
    key = "logprobs" if "logprobs" in tt else "logits"
    kl = torch.empty(n, dtype=torch.float64)
    agree = torch.empty(n, dtype=torch.bool)
    tt_top1 = torch.empty(n, dtype=torch.long)
    ref_top1 = torch.empty(n, dtype=torch.long)
    for s in range(0, n, block):
        r = _logp(ref_lp[s : s + block].float())  # renormalise (fp16 storage)
        t = _logp(tt[key][s : s + block].float())
        p = r.exp()
        kl[s : s + block] = (p * (r - t)).sum(-1)
        ref_top1[s : s + block] = r.argmax(-1)
        tt_top1[s : s + block] = t.argmax(-1)
        agree[s : s + block] = ref_top1[s : s + block] == tt_top1[s : s + block]
    return kl, agree, tt_top1


def bucket_stats(pos, kl, agree, extra=None):
    out = {}
    for (lo, hi), lab in zip(zip(EDGES[:-1], EDGES[1:]), LABELS):
        m = (pos >= lo) & (pos < hi)
        out[lab] = _stats(kl[m], agree[m])
    out["all"] = _stats(kl, agree)
    return out


def _stats(kl, agree):
    n = kl.numel()
    if n == 0:
        return {"n": 0}
    q = torch.quantile(kl.double(), 0.95).item() if n > 1 else kl.item()
    return {
        "n": n,
        "kl_mean": kl.mean().item(),
        "kl_p95": q,
        "kl_max": kl.max().item(),
        "top1_agree": agree.float().mean().item(),
    }


def compare(ref, tt):
    rpos = ref["positions"].long()
    tpos = tt["positions"].long()
    common = set(rpos.tolist()) & set(tpos.tolist())
    if "scoreable_positions" in ref:
        common &= set(ref["scoreable_positions"].tolist())
    missing = len(set(rpos.tolist()) - set(tpos.tolist()))
    pos = sorted(common)
    ri = {int(p): i for i, p in enumerate(rpos.tolist())}
    ti = {int(p): i for i, p in enumerate(tpos.tolist())}
    rsel = torch.tensor([ri[p] for p in pos])
    tsel = torch.tensor([ti[p] for p in pos])
    key = "logprobs" if "logprobs" in tt else "logits"
    kl, agree, _ = per_position(ref["logprobs"][rsel], {key: tt[key][tsel]})
    res = bucket_stats(torch.tensor(pos), kl, agree)
    res["_meta"] = {
        "n_compared": len(pos),
        "ref_positions_missing_in_tt": missing,
        "ref_quant_kl_floor_mean": float(ref["quant_kl"][rsel].mean()) if "quant_kl" in ref else None,
    }
    return res, pos, kl, agree


def fmt(res):
    lines = [f"{'bucket':<15}{'n':>6}{'KL mean':>12}{'KL p95':>12}{'KL max':>12}{'top1 agree':>12}"]
    for lab in LABELS + ["all"]:
        s = res.get(lab, {"n": 0})
        if s["n"] == 0:
            lines.append(f"{lab:<15}{0:>6}")
            continue
        lines.append(
            f"{lab:<15}{s['n']:>6}{s['kl_mean']:>12.3e}{s['kl_p95']:>12.3e}{s['kl_max']:>12.3e}{s['top1_agree']:>12.4f}"
        )
    m = res["_meta"]
    lines.append(
        f"compared {m['n_compared']} positions; ref positions missing in TT file: {m['ref_positions_missing_in_tt']}; "
        f"fp16 storage KL floor of ref {m['ref_quant_kl_floor_mean']}"
    )
    return "\n".join(lines)


def selfcheck(path):
    ref = torch.load(path)
    res, pos, kl, agree = compare(ref, {"positions": ref["positions"], "logprobs": ref["logprobs"]})
    print("self-check fp32 vs itself:\n" + fmt(res))
    assert res["all"]["kl_max"] < 1e-9 and res["all"]["top1_agree"] == 1.0, "self KL is not 0"
    # formula check against torch KL on a tiny random case
    a, b = torch.randn(5, 11).double(), torch.randn(5, 11).double()
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    k1 = (la.exp() * (la - lb)).sum(-1)
    k2 = torch.nn.functional.kl_div(lb, la, log_target=True, reduction="none").sum(-1)
    assert torch.allclose(k1, k2)
    # noise sanity: gaussian logit noise sigma=0.1 gives KL ~ sigma^2/2 * Var_p(noise-direction) -> small positive, monotone in sigma
    lp = ref["logprobs"][:16]
    prev = 0.0
    for sigma in (0.02, 0.1, 0.5):
        g = torch.Generator().manual_seed(0)
        noisy = lp.float() + sigma * torch.randn(lp.shape, generator=g)
        r2, *_ = compare(
            {"positions": ref["positions"][:16], "logprobs": lp}, {"positions": ref["positions"][:16], "logits": noisy}
        )
        k = r2["all"]["kl_mean"]
        print(f"  logit noise sigma {sigma}: KL mean {k:.3e}, top1 {r2['all']['top1_agree']:.3f}")
        assert k > prev
        prev = k
    print("self-check OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref")
    ap.add_argument("--tt")
    ap.add_argument("--json")
    ap.add_argument("--selfcheck")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck(a.selfcheck)
    if not (a.ref and a.tt):
        ap.error("need --ref and --tt (or --selfcheck)")
    ref = torch.load(a.ref)
    tt = torch.load(a.tt)
    res, *_ = compare(ref, tt)
    print(fmt(res))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
