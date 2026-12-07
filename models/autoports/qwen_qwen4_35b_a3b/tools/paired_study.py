# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Paired comparison of precision-study variants against a base variant, all scored against the fp32 reference on
the same positions: per-position KL(fp32 || variant) and top-1 agreement, then 95% block-bootstrap intervals on the
paired differences (variant - base) of KL mean, KL p95 and top-1 (blocks of --block consecutive scored positions,
resampled within each text; positions are autocorrelated through route-flip cascades, so an iid bootstrap would be too
narrow). Pools: every scored position of every text, and the model-written (assistant) positions only.

  python -m models.autoports.qwen_qwen4_35b_a3b.tools.paired_study --dir OUT --base dense8_exp8_gr16 \
      --variants v1_ple_tab8,dense8_exp8_gr8 --texts reasoning,code,agentic,golden,long2,long3

Inputs: OUT/<text>_<variant>.pt (precision_study --save-logits); the fp32 reference REF/accuracy/<text>.pt, or for
golden OUT/golden_fp32.pt (precision_study --save-ref; positions 16.. scored, all user text).
"""
import argparse
import json

import torch

from models.autoports.qwen_qwen4_35b_a3b.reference.accuracy.score import kl_rows


def load_text(text, d, ref_dir, names):
    """-> dict name -> (kl [n], agree [n]); assistant mask [n]"""
    if text == "golden":
        ref = torch.load(f"{d}/golden_fp32.pt")
        rl = ref["logits"][16:]
        pos = torch.arange(16, len(ref["logits"]))
        asst = torch.zeros(len(pos), dtype=torch.bool)
        get = lambda n: torch.load(f"{d}/golden_{n}.pt")["logits"][16:]
    else:
        ref = torch.load(f"{ref_dir}/{text}.pt", mmap=True)
        sc = ref["scored"].bool()
        files = {n: torch.load(f"{d}/{text}_{n}.pt", mmap=True) for n in names}
        # scored reference positions present in every variant file (device runs store a subset, e.g. from p0 on)
        have = set(ref["positions"][sc].tolist())
        for t in files.values():
            have &= set(t["positions"].tolist())
        keep = torch.tensor([bool(sc[i]) and int(p) in have for i, p in enumerate(ref["positions"].tolist())])
        pos = ref["positions"][keep]
        rl = ref["logits"][keep]
        asst = ref["categories"][pos + 1] == 2

        def get(n):
            t = files[n]
            assert torch.equal(t["token_ids"][: len(ref["token_ids"])], ref["token_ids"][: len(t["token_ids"])])
            idx = {int(p): i for i, p in enumerate(t["positions"].tolist())}
            return t["logits"][torch.tensor([idx[int(p)] for p in pos])]

    out = {}
    rl = rl.float()
    for n in names:
        tl = get(n).float()
        out[n] = (kl_rows(rl, tl), rl.argmax(-1) == tl.argmax(-1))
    out["_pos"] = pos
    return out, asst


def blocks(n, b):
    return [torch.arange(s, min(n, s + b)) for s in range(0, n, b)]


def stats(kl, ag):
    return torch.stack([kl.mean(), torch.quantile(kl, 0.95), ag.float().mean()])


def boot(per_text, base, var, B, block, seed=0):
    """per_text: list of (data dict, mask). -> point (3,) for base, var, diff; CI (2,3) of diff."""
    g = torch.Generator().manual_seed(seed)
    tb = [blocks(int(m.sum()), block) for _, m in per_text]
    sel = [(dd[base][0][m].double(), dd[base][1][m], dd[var][0][m].double(), dd[var][1][m]) for dd, m in per_text]

    def pooled(idx_lists):
        kb, ab, kv, av = [], [], [], []
        for (k0, a0, k1, a1), idx in zip(sel, idx_lists):
            kb.append(k0[idx]), ab.append(a0[idx]), kv.append(k1[idx]), av.append(a1[idx])
        sb, sv = stats(torch.cat(kb), torch.cat(ab)), stats(torch.cat(kv), torch.cat(av))
        return sb, sv, sv - sb

    full = [torch.arange(len(s[0])) for s in sel]
    pb, pv, pd = pooled(full)
    ds = []
    for _ in range(B):
        idx = []
        for bl in tb:
            if not bl:
                idx.append(torch.zeros(0, dtype=torch.long))
                continue
            pick = torch.randint(len(bl), (len(bl),), generator=g)
            idx.append(torch.cat([bl[i] for i in pick.tolist()]))
        ds.append(pooled(idx)[2])
    ds = torch.stack(ds)
    ci = torch.quantile(ds, torch.tensor([0.025, 0.975], dtype=ds.dtype), dim=0)
    return pb, pv, pd, ci, sum(len(s[0]) for s in sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref-dir", default="/home/ubuntu/bringup/ref/accuracy")
    ap.add_argument("--base", default="dense8_exp8_gr16")
    ap.add_argument("--variants", required=True)
    ap.add_argument("--texts", default="reasoning,code,agentic,golden")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--json")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--buckets", action="store_true", help="also pool by position bucket (reference/accuracy/score.py)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    vs = a.variants.split(",")
    data = {t: load_text(t, a.dir, a.ref_dir, [a.base] + vs) for t in a.texts.split(",")}
    res = {}
    rows = []
    for v in vs:
        pools = {f"text {t}": [(data[t][0], torch.ones_like(data[t][1]))] for t in data}
        pools["ALL"] = [(dd, torch.ones_like(m)) for dd, m in data.values()]
        pools["ALL model-written"] = [(dd, m) for dd, m in data.values()]
        if a.buckets:
            from models.autoports.qwen_qwen4_35b_a3b.reference.accuracy.score import BUCKETS

            for lo, hi in zip(BUCKETS[:-1], BUCKETS[1:]):
                pools[f"pos {lo}-{hi if hi < 1 << 30 else 'inf'}"] = [
                    (dd, (dd["_pos"] >= lo) & (dd["_pos"] < hi)) for dd, m in data.values()
                ]
        for pname, pt in pools.items():
            pt = [(dd, m) for dd, m in pt if m.any()]
            if not pt:
                continue
            pb, pv, pd, ci, n = boot(pt, a.base, v, a.B, a.block)
            r = dict(n=n, base=pb.tolist(), var=pv.tolist(), diff=pd.tolist(), lo=ci[0].tolist(), hi=ci[1].tolist())
            res[f"{v} | {pname}"] = r
            rows.append(
                f"{v:<22} {pname:<20} n={n:>5}  KL mean {pb[0]:.4f} -> {pv[0]:.4f} d {pd[0]:+.4f} "
                f"[{ci[0,0]:+.4f},{ci[1,0]:+.4f}]  p95 {pb[1]:.3f} -> {pv[1]:.3f} d {pd[1]:+.3f} "
                f"[{ci[0,1]:+.3f},{ci[1,1]:+.3f}]  top1 {100*pb[2]:.2f} -> {100*pv[2]:.2f} d {100*pd[2]:+.2f} "
                f"[{100*ci[0,2]:+.2f},{100*ci[1,2]:+.2f}]"
            )
            print(rows[-1], flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
