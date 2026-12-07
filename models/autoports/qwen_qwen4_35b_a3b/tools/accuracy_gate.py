# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Device accuracy vs fp32 against the per-text bounds of tests/test_generator_accuracy.py (no ttnn; ref_env):

  /home/ubuntu/bringup/ref_env/bin/python -m models.autoports.qwen_qwen4_35b_a3b.tools.accuracy_gate \
      --tt /home/ubuntu/bringup/ref/accuracy_tt/p16 [--B 1] [--cases reasoning,code,agentic,long]

Per short case: the device file <tt>/<case>_B<B>.pt and the v1 CPU emulation <v1>/<case>_dense8_exp8_gr16.pt are both
scored against <ref>/<case>.pt (reference/accuracy/score.py), per position bucket and token category, restricted to the
positions present in the device file (the v1 file covers every position). Bound per row: device KL mean <= max(1.25 x
v1, v1 + 0.02), device top-1 >= v1 top-1 - 1.5 pt. Long: the 32768-65536 bucket's top-1 >= the short cases' pooled
device top-1 - 2 pt and KL mean <= 1.25 x their pooled device KL mean. long2 (second 32K text, ~1300 model-written
response positions): the same long rule, alone and pooled with long (n-weighted; the pooled row is the resolvable
one), plus the v1 rule per bucket when its emulation <v1>/long2_dense8_exp8_gr16.pt exists (stored positions only).
"""

import argparse
import json
import os

import torch

from models.autoports.qwen_qwen4_35b_a3b.reference.accuracy.score import score

REF = "/home/ubuntu/bringup/ref/accuracy"
V1 = "/home/ubuntu/bringup/ref/accuracy_v1b"  # emulation at bc68aa0131e (GDN in_proj bf8); accuracy_v1 = pre-fix


def subset(v1_path, tt_path, out_path):
    """the v1 file restricted to the device file's positions (same scored set)"""
    v, t = torch.load(v1_path, mmap=True), torch.load(tt_path, mmap=True)
    at = {int(p): i for i, p in enumerate(v["positions"].tolist())}  # the v1 file may hold only some positions
    keep = [p for p in t["positions"].tolist() if int(p) in at]
    rows = torch.tensor([at[int(p)] for p in keep])
    torch.save(dict(positions=torch.tensor(keep), logits=v["logits"][rows].clone(), token_ids=v["token_ids"]), out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tt", required=True)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--cases", default="reasoning,code,agentic,long")
    a = ap.parse_args()
    cases = a.cases.split(",")
    rows, defects, short = [], [], []
    for c in cases:
        tt = f"{a.tt}/{c}_B{a.B}.pt"
        if not os.path.exists(tt):
            print(f"{c}: no device file {tt}")
            continue
        d = score(f"{REF}/{c}.pt", tt)
        json.dump(d, open(f"{a.tt}/{c}_B{a.B}_score.json", "w"), indent=1)
        if c == "long":
            continue
        if c in ("long2", "long3") and not os.path.exists(f"{V1}/{c}_dense8_exp8_gr16.pt"):
            continue
        if c not in ("long2", "long3"):
            short.append(d["overall"])
        sub = f"{a.tt}/{c}_v1_subset.pt"
        subset(f"{V1}/{c}_dense8_exp8_gr16.pt", tt, sub)
        v = score(f"{REF}/{c}.pt", sub)
        for kind in ("overall", "buckets", "categories"):
            dd = {"": d[kind]} if kind == "overall" else d[kind]
            vv = {"": v[kind]} if kind == "overall" else v[kind]
            for k, s in dd.items():
                r = vv.get(k)
                if r is None or s is None:
                    continue
                kl_b = max(1.25 * r["kl_mean"], r["kl_mean"] + 0.02)
                t1_b = r["top1"] - 0.015
                ok = s["kl_mean"] <= kl_b and s["top1"] >= t1_b
                name = f"{c} {kind[:3] if kind != 'overall' else 'all'} {k}".strip()
                rows.append(
                    (name, s["n"], s["kl_mean"], s["kl_p95"], s["top1"], r["kl_mean"], r["top1"], kl_b, t1_b, ok)
                )
                if not ok:
                    defects.append(name)
    longs = [c for c in ("long", "long2", "long3") if c in cases and os.path.exists(f"{a.tt}/{c}_B{a.B}.pt")]
    if longs and short:
        n = sum(s["n"] for s in short)
        kl = sum(s["kl_mean"] * s["n"] for s in short) / n
        t1 = sum(s["top1"] * s["n"] for s in short) / n
        pooled = {}
        for c in longs:
            d = json.load(open(f"{a.tt}/{c}_B{a.B}_score.json"))
            for k, s in d["buckets"].items():
                if not k.startswith("32768"):
                    continue
                pooled.setdefault(k, []).append(s)
                ok = s["kl_mean"] <= 1.25 * kl and s["top1"] >= t1 - 0.02
                rows.append(
                    (f"{c} bkt {k}", s["n"], s["kl_mean"], s["kl_p95"], s["top1"], kl, t1, 1.25 * kl, t1 - 0.02, ok)
                )
                if not ok:
                    defects.append(f"{c} {k}")
        for k, ss in pooled.items():
            if len(ss) < 2:
                continue
            m = sum(s["n"] for s in ss)
            pk, pt = sum(s["kl_mean"] * s["n"] for s in ss) / m, sum(s["top1"] * s["n"] for s in ss) / m
            ok = pk <= 1.25 * kl and pt >= t1 - 0.02
            rows.append(
                (f"{'+'.join(longs)} bkt {k}", m, pk, float("nan"), pt, kl, t1, 1.25 * kl, t1 - 0.02, ok)
            )  # p95 does not pool
            if not ok:
                defects.append(f"{'+'.join(longs)} {k}")
    print("| row | n | KL mean | KL p95 | top-1 | v1 KL | v1 top-1 | KL bound | top-1 bound | |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]:.4f} | {r[3]:.4f} | {100 * r[4]:.2f}% | {r[5]:.4f} | {100 * r[6]:.2f}% | "
              f"{r[7]:.4f} | {100 * r[8]:.2f}% | {'ok' if r[9] else 'DEFECT'} |")  # fmt: skip
    print("DEFECTS:", defects if defects else "none")


if __name__ == "__main__":
    main()
