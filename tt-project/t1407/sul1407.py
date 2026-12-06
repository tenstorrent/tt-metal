"""Second near-copy measure over nearcopy1407.py rows (task 1407), from the stored pair-difference series d.

sulphur's measure as its note 5cca2291542903ab describes it: near-duplicate pairs = d < 0.15 * median(d); the
strongest period of d (FFT of d minus its mean, the peak bin's share of the power outside DC); the mod-3 and mod-4
phase means over the mean of d; its pass bar: every mod-3 phase within 15% of the mean.
usage: sul1407.py ROWS.jsonl [whole|win|box] [name filter ...]
"""
import json, sys
import numpy as np


def sul(v):
    v = np.asarray(v, float)
    med, mean = float(np.median(v)), float(v.mean())
    idx = np.arange(1, len(v) + 1)
    x = v - mean
    p = np.abs(np.fft.rfft(x)) ** 2
    p[0] = 0.0
    k = int(np.argmax(p))
    period = len(v) / k if k else 0.0
    share = float(p[k] / p.sum()) if p.sum() > 0 else 0.0
    ph3 = [float(v[idx % 3 == r].mean() / mean) for r in range(3)]
    ph4 = [float(v[idx % 4 == r].mean() / mean) for r in range(4)]
    return {"near15": float((v < 0.15 * med).mean()), "near25": float((v < 0.25 * med).mean()),
            "period": round(period, 2), "share": round(share, 3), "ph3": [round(a, 2) for a in ph3],
            "ph4": [round(a, 2) for a in ph4], "bar3": all(abs(a - 1.0) <= 0.15 for a in ph3)}


def main():
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    tag = sys.argv[2] if len(sys.argv) > 2 else "whole"
    flt = sys.argv[3:]
    print(f"# measure={tag}  name | near25% | near15% | period (power share) | mod-3 phases/mean | mod-4 phases/mean | sulphur's bar (mod-3 within 15%)")
    for r in rows:
        if "error" in r:
            print(r["path"], "ERROR", r["error"]); continue
        nm = r.get("label") or r.get("name") or r["path"].split("/")[-1]
        if flt and not any(f in nm or f in r["path"] for f in flt):
            continue
        s = sul(r[tag]["d"])
        print(f"{nm[:46]:46s} {100*s['near25']:5.1f}% {100*s['near15']:5.1f}% period {s['period']:5.2f} ({s['share']:.2f}) "
              f"mod3 {' '.join('%.2f' % a for a in s['ph3'])} | mod4 {' '.join('%.2f' % a for a in s['ph4'])} | {'holds' if s['bar3'] else 'MISS'}")


if __name__ == "__main__":
    main()
