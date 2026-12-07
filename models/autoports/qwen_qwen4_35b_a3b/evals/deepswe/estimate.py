#!/usr/bin/env python3
"""Wall-time estimates for gpqa10/gpqa198/deepswe-short/deepswe-full from served speed (stdlib only).

  python estimate.py                                   # default grid
  python estimate.py --tps 25 --conc 32 --prefill 2000 # one point
  python estimate.py --gpqa-samples RESULTS/samples.jsonl   # use measured GPQA output tokens instead of the prior

Model
- GPQA: one call per question; output tokens per question drawn (deterministically, quantiles) from a
  lognormal fitted per level to facts.md (GLM/Nemotron medians/p90s: easy 2.5-8K/34-49K, hard ugrad 7-15K/40-43K,
  hard grad 18-22K/42-51K) and capped at max_tokens; or measured tokens from a previous run. Questions are
  greedily scheduled, longest first, on `conc` slots each decoding at `tps` tokens/s (per-user rate measured AT
  that concurrency). Wall = makespan + prefill (negligible). The longest answers set the wall time; a single
  loop to a 131K cap at 20 tok/s alone takes 1.8 h.
- DeepSWE: per task, the leaderboard's qwen3.8-max[xhigh] medians (steps, output tokens, input and cached
  tokens; https://deepswe.datacurve.ai/artifacts/v1.1/trials.json), as the closest model on the board. Agent time =
  output/tps + uncached prompt tokens/prefill + steps * (tool exec + per-call overhead), capped at the 10800 s
  agent timeout; trial = agent + container start (45 s measured) + verifier (60 s typical; 20-130 s measured).
  Tasks scheduled longest first on `conc` trial slots (Docker bridge limit: about 14 concurrent trials here).
  Uncached prompt assumes the server's prefix cache holds each trial's conversation (~95% hit on the
  leaderboard); without prefix caching every call re-prefills the whole conversation (--no-prefix-cache).
"""
import argparse
import json
import math
import os

LB = "/home/ubuntu/bringup/evals_ab/sources/lb/trials.json"
GPQA_LEVELS = {  # level: (count in Diamond, median, p90) — middle of the two models in facts.md
    "easy": (52, 5000, 41000),
    "hard_ugrad": (62, 11000, 41500),
    "hard_grad": (82, 20000, 46500),
    "post": (2, 20000, 46500),
}
GPQA10_LEVELS = {"easy": 3, "hard_ugrad": 3, "hard_grad": 4}


def lognorm_quantiles(n, med, p90, cap):
    sigma = math.log(p90 / med) / 1.2816
    out = []
    for i in range(n):
        q = (i + 0.5) / n
        # inverse normal CDF (Acklam-free approximation via erfinv by bisection)
        lo, hi = -8.0, 8.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < q:
                lo = mid
            else:
                hi = mid
        out.append(min(cap, med * math.exp(sigma * lo)))
    return out


def makespan(durations, slots):
    import heapq

    h = [0.0] * slots
    for d in sorted(durations, reverse=True):
        t = heapq.heappop(h)
        heapq.heappush(h, t + d)
    return max(h)


def gpqa_tokens(which, cap, samples=None):
    if samples:
        return [s["completion_tokens"] or 0 for s in samples]
    toks = []
    levels = GPQA10_LEVELS if which == "gpqa10" else {k: v[0] for k, v in GPQA_LEVELS.items()}
    for lv, n in levels.items():
        toks += lognorm_quantiles(n, GPQA_LEVELS[lv][1], GPQA_LEVELS[lv][2], cap)
    return toks


def deepswe_tasks(which):
    rows = [r for r in json.load(open(LB))["rows"] if r["included_in_score"] and r["model"] == "qwen3-8-max"]
    by = {}
    for r in rows:
        by.setdefault(r["task_name"], []).append(r)
    med = lambda v: sorted(v)[len(v) // 2]
    tasks = {
        t: {
            "steps": med([r["n_agent_steps"] or 0 for r in v]),
            "out": med([r["n_output_tokens"] or 0 for r in v]),
            "inp": med([r["n_input_tokens"] or 0 for r in v]),
            "uncached": med([max(0, (r["n_input_tokens"] or 0) - (r["n_cache_tokens"] or 0)) for r in v]),
        }
        for t, v in by.items()
    }
    if which == "deepswe-short":
        tasks = {
            k: v for k, v in tasks.items() if k in ("ofetch-per-origin-circuit-breaker", "helm-array-merge-strategies")
        }
    return tasks


def deepswe_wall(tasks, tps, conc, prefill, tool_s=3.0, call_overhead_s=1.0, prefix_cache=True, out_scale=1.0):
    durs, capped = [], 0
    for t in tasks.values():
        newp = t["uncached"] if prefix_cache else t["inp"]
        a = out_scale * t["out"] / tps + newp / prefill + t["steps"] * (tool_s + call_overhead_s)
        if a > 10800:
            capped += 1
            a = 10800
        durs.append(a + 45 + 60)
    return makespan(durs, conc), capped, sum(durs)


def fmt(s):
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--tps", type=float, nargs="*", default=[10, 20, 30, 50], help="decode tokens/s per user at that concurrency"
    )
    ap.add_argument("--conc", type=int, nargs="*", default=[8, 16, 32])
    ap.add_argument("--prefill", type=float, default=2000, help="served prefill tokens/s (new tokens)")
    ap.add_argument("--max-tokens", type=int, default=131072)
    ap.add_argument("--gpqa-samples", help="samples.jsonl from a previous GPQA run (uses its output tokens)")
    ap.add_argument(
        "--swe-out-scale",
        type=float,
        default=1.0,
        help="scale qwen3.8-max[xhigh] output tokens (e.g. 0.6 for a more concise model)",
    )
    ap.add_argument("--no-prefix-cache", action="store_true")
    a = ap.parse_args()
    samples = [json.loads(l) for l in open(a.gpqa_samples)] if a.gpqa_samples else None
    print(
        f"prefill {a.prefill:.0f} tok/s, GPQA cap {a.max_tokens}, DeepSWE out scale {a.swe_out_scale}, "
        f"prefix cache {'off' if a.no_prefix_cache else 'on'}"
    )
    print("| eval | tok/s/user | concurrency | wall | notes |\n|---|---|---|---|---|")
    for ev in ("gpqa10", "gpqa198"):
        toks = gpqa_tokens(ev, a.max_tokens, samples if (samples and ev == "gpqa198") else None)
        for tps in a.tps:
            for c in a.conc:
                w = makespan([t / tps for t in toks], c) + 30
                print(
                    f"| {ev} | {tps:g} | {c} | {fmt(w)} | {sum(toks) / 1e6:.2f}M output tokens, longest {max(toks) / 1e3:.0f}K |"
                )
    if os.path.exists(LB):
        for ev in ("deepswe-short", "deepswe-full"):
            tasks = deepswe_tasks(ev)
            for tps in a.tps:
                for c in (
                    [1] if ev == "deepswe-short" else [c for c in a.conc if c <= 14] + [c for c in a.conc if c > 14]
                ):
                    w, capped, total = deepswe_wall(
                        tasks,
                        tps,
                        c if ev != "deepswe-short" else 2,
                        a.prefill,
                        prefix_cache=not a.no_prefix_cache,
                        out_scale=a.swe_out_scale,
                    )
                    note = f"{len(tasks)} tasks, {capped} hit the 3 h agent cap, {fmt(total)} trial-time"
                    if ev == "deepswe-full" and c > 14:
                        note += "; needs more Docker bridge networks than the default pool allows (about 14 trials)"
                    print(f"| {ev} | {tps:g} | {c if ev != 'deepswe-short' else 2} | {fmt(w)} | {note} |")
                if ev == "deepswe-short":
                    continue


if __name__ == "__main__":
    main()
