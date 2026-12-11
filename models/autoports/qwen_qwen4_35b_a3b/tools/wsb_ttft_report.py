#!/usr/bin/env python
"""Workstream B TTFT budget of a streaming soak (wsb_soak.py --stream) + the server's steps.jsonl.

  python tools/wsb_ttft_report.py SOAK.jsonl STEPS.jsonl [--skip-s 0]

Client side: warm turns (cached > 0): TTFT p50 / p90 / max, new tokens, prefix. Server side: single-row prefill steps
fit ms = fixed + new * a + prefix * b (steps <= 8192 new), steps per warm turn (1 + cut steps per final step), and the
per-turn budget: fixed x steps + new tokens + prefix x steps (model) vs the measured TTFT; the rest = queue (other
sessions' prefill / decode steps ahead of it) + host / HTTP.
"""
import json
import sys

import numpy as np

soak, steps = sys.argv[1], sys.argv[2]
R = [json.loads(x) for x in open(soak)]
W = [r for r in R if r.get("ok") and r.get("cached") and r.get("ttft") is not None]
C = [r for r in R if r.get("ok") and not r.get("cached") and r.get("ttft") is not None]
q = lambda a, p: float(np.percentile(a, p)) if len(a) else float("nan")  # noqa: E731
tt = np.array([r["ttft"] for r in W])
new = np.array([r["ctx"] - r["cached"] for r in W])
pre = np.array([r["cached"] for r in W])
print(
    f"[ttft] warm turns {len(W)} (cold {len(C)}, failed {sum(not r.get('ok') for r in R)}): new tokens median "
    f"{np.median(new):.0f} (p10 {q(new, 10):.0f} p90 {q(new, 90):.0f}), prefix median {np.median(pre) / 1e3:.0f}K"
)
print(
    f"[ttft] client TTFT warm: p50 {q(tt, 50):.3f} s  p90 {q(tt, 90):.3f} s  max {tt.max():.3f} s  mean {tt.mean():.3f} s"
)
S = [json.loads(x) for x in open(steps)]
P = [s for s in S if s["kind"] == "prefill"]
P1 = [s for s in P if s["rows"] == 1]
# chains: a single-row step starting where an open chain ended continues it (one request); a final step closes it.
# Warm chains start past 0 (prefix-cache hit); cold chains (start 0) are left out of the fit and the step count
open_, chains = {}, []
for s in P1:
    st, en = s["starts"][0], s["ends"][0]
    ch = open_.pop(st, None) if st else None
    ch = (ch or []) + [s]
    if s["intermediate"][0]:
        open_[en] = ch
    else:
        chains.append(ch)
warm = [c for c in chains if c[0]["starts"][0] > 0]
WS = [s for c in warm for s in c]
X = np.array([(s["ends"][0] - s["starts"][0], s["starts"][0], s["ms"]) for s in WS], float)
X = X[X[:, 0] <= 4096]  # turn-sized steps (a restarted session's long re-prefill is 8K chunks)
A = np.c_[np.ones(len(X)), X[:, 0], X[:, 1]]
f, a, b = np.linalg.lstsq(A, X[:, 2], rcond=None)[0]
spt = len(WS) / max(1, len(warm))
pf = np.array([sum(s["ms"] for s in c) for c in warm])
print(
    f"[ttft] prefill steps {len(P)} (multi-row {len(P) - len(P1)}); warm turns seen by the server {len(warm)}: "
    f"{spt:.2f} steps per turn, prefill per turn median {np.median(pf):.0f} ms p90 {q(pf, 90):.0f} ms"
)
pr = X[:, 1].max() / max(1.0, X[:, 1].min())
print(
    f"[ttft] warm step fit (steps <= 4096 new): {f:.0f} ms + {a:.3f} ms/new + {b * 1000:.2f} ms/1K prefix (n={len(X)}, "
    f"prefix range x{pr:.1f}{': fixed / prefix split poorly determined' if pr < 2 else ''})"
)
sm = X[X[:, 0] <= 256]
if len(sm):
    print(
        f"[ttft] short steps (<= 256 new, n={len(sm)}): median {np.median(sm[:, 2]):.0f} ms at prefix median "
        f"{np.median(sm[:, 1]) / 1e3:.0f}K (= fixed + prefix part of one step)"
    )
D = [s for s in S if s["kind"] == "decode"]
if D:
    dm = np.array([s["ms"] for s in D])
    print(f"[ttft] decode steps {len(D)}: median {np.median(dm):.1f} ms, p99 {q(dm, 99):.1f} ms")
nm, pm = float(np.median(new)), float(np.median(pre))
fx, nw, px = spt * f, a * nm, spt * b * pm
srv = fx + nw + px
print(
    f"[ttft] budget at the median turn ({nm:.0f} new on {pm / 1e3:.0f}K): fixed {fx:.0f} ms ({spt:.2f} x {f:.0f}) + "
    f"new tokens {nw:.0f} ms + prefix {px:.0f} ms = prefill {srv:.0f} ms; measured TTFT p50 {1000 * q(tt, 50):.0f} ms "
    f"-> queue + host/HTTP {1000 * q(tt, 50) - srv:.0f} ms"
)
