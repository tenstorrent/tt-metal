# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: fit the collective constants of prefill_layouts.py from the ring-window records (b6/ring/ring4.jsonl, pair2.jsonl) -> b6/ring/fit.json.
Each op: us = fixed + slope x bytes (least squares over the measured payloads); the model constants follow from the slopes (see the mapping in prefill_layouts.apply_ring_fit).
env -u TT_VISIBLE_DEVICES python fit_ring.py"""
import json
from pathlib import Path

RING = Path("/home/ttuser/ssinghal/qwen4_program/b6/ring")


def lsq(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b  # fixed us, slope us / byte


def load(name):
    p = RING / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.startswith("{")] if p.exists() else []


def fit(rows, op, width=None, key="bytes_in_per_chip"):
    pts = sorted(
        {
            (r[key], r["us"])
            for r in rows
            if r.get("ev") == "coll" and r["op"] == op and (width is None or r.get("W") == width)
        }
    )
    return (lsq([p[0] for p in pts], [p[1] for p in pts]), pts) if len(pts) >= 3 else (None, pts)


def main():
    out = {"ring": {}, "pair": {}}
    r4, r2 = load("ring4.jsonl"), load("pair2.jsonl")
    for op in ("ar", "rs", "ag", "rs_tok", "ag_tok"):
        f, pts = fit(r4, op, 2048)
        if f:
            out["ring"][op] = dict(fixed_us=f[0], slope_us_per_byte=f[1], n=len(pts))
    for w in (2048, 8192):
        f, pts = fit(r4, "a2a", w)
        if f:
            out["ring"][f"a2a_W{w}"] = dict(fixed_us=f[0], slope_us_per_byte=f[1], n=len(pts))
    for op in ("ar", "rs", "ag", "rs_tok", "ag_tok"):
        f, pts = fit(r2, op, 2048)
        if f:
            out["pair"][op] = dict(fixed_us=f[0], slope_us_per_byte=f[1], n=len(pts))
    pts = sorted({(r["bytes_in_per_chip"], r["us"]) for r in r4 if r.get("ev") == "coll" and r["op"] == "p2p_hop1"})
    if len(pts) >= 2:
        f = lsq([p[0] for p in pts], [p[1] for p in pts])
        out["p2p_hop1"] = dict(fixed_us=f[0], slope_us_per_byte=f[1], n=len(pts), points=pts)
    (RING / "fit.json").write_text(json.dumps(out, indent=1))
    for grp, d in out.items():
        for k, v in d.items() if isinstance(d, dict) and "fixed_us" not in d else [(grp, d)]:
            print(
                f"{grp:5s} {k:10s} fixed {v['fixed_us']:7.1f} us   slope {v['slope_us_per_byte']*1e3:8.4f} us/KB  (= {1e-3/v['slope_us_per_byte'] if v['slope_us_per_byte']>0 else 0:6.1f} GB/s of the per-chip bytes)  n={v['n']}"
            )


if __name__ == "__main__":
    main()
