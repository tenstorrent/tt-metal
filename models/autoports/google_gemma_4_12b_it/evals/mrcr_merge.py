#!/usr/bin/env python
"""Merge MRCR reply logs (e.g. an upto64k run and a 64k-128k run = the upto128k set) into one summary: mean over
samples, per-bin means and their average (the card's "128k (average)" reading), CIs, and the share of replies that
end inside the thinking block (finish=stop, thinking present, empty answer) per bin.
usage: python mrcr_merge.py out.json a.replies.jsonl b.replies.jsonl ..."""
import json
import random
import sys


def main():
    out, files = sys.argv[1], sys.argv[2:]
    recs = {}
    for f in files:
        for l in open(f):
            r = json.loads(l)
            recs[r["id"]] = r
    recs = list(recs.values())
    by = {}
    for r in recs:
        by.setdefault(r["bin"], []).append(r)
    order = ["[4K,8K]", "(8K,16K]", "(16K,32K]", "(32K,64K]", "(64K,128K]"]
    bins = {}
    for b in [b for b in order if b in by] + [b for b in by if b not in order]:
        v = by[b]
        sc = [x["score"] for x in v]
        cut = sum(
            1
            for x in v
            if x.get("finish") == "stop" and not (x.get("content") or "").strip() and (x.get("reasoning") or "").strip()
        )
        bins[b] = dict(
            n=len(v),
            score=100 * sum(sc) / len(v),
            hash_ok=sum(1 for x in v if x["hash_ok"]),
            hit_cap=sum(1 for x in v if x.get("finish") == "length"),
            stop_inside_thinking=cut,
        )
    sc = [r["score"] for r in recs]
    n = len(sc)
    mean = sum(sc) / n
    sd = (sum((x - mean) ** 2 for x in sc) / (n - 1)) ** 0.5
    rng = random.Random(0)
    boot = []
    for _ in range(2000):  # stratified bootstrap of the bin average
        m = []
        for v in by.values():
            s = [rng.choice(v)["score"] for _ in v]
            m.append(sum(s) / len(s))
        boot.append(100 * sum(m) / len(m))
    boot.sort()
    res = dict(
        eval="mrcr8_upto128k_merged",
        files=files,
        n=n,
        score_sample_mean=100 * mean,
        ci95_sample_mean=[100 * (mean - 1.96 * sd / n**0.5), 100 * (mean + 1.96 * sd / n**0.5)],
        score_bin_average=sum(b["score"] for b in bins.values()) / len(bins),
        ci95_bin_average_bootstrap=[boot[50], boot[1949]],
        by_bin=bins,
        card_reference=43.4,
    )
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
