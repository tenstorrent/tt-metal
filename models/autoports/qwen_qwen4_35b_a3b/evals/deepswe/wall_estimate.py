#!/usr/bin/env python3
"""DeepSWE-full wall time and KV-pool pressure from run B's per-task data (113 trials, high effort).

Per task (B's trajectory: calls, output tokens, prompt tokens not served from the prefix cache, peak context):
  T_i = out_i / tps(c) + new_prefill_i / prefill_rate + calls_i * (tool_s + call_overhead_s) + setup_s + verifier_i
Tasks are list-scheduled on c slots in a random order (Pier dispatches in shuffled order); repeated over --orders
random orders. Wall = makespan. KV: each live task's context grows linearly from --ctx0 to its peak over its agent
time; the script reports the share of wall time where the live contexts' sum exceeds the pool (then vLLM evicts
cached prefixes and long turns re-prefill cold: B's stall mode) and the share with any context at max_model_len.

  python3 wall_estimate.py --b-tsv W/sources/b_full_pertask.tsv --tps 4:95,6:85,8:78 --prefill 3000 --pool 1150000
"""
import argparse
import csv
import random
import statistics as st


def load(p):
    rows = []
    for r in csv.DictReader(open(p), delimiter="\t"):
        f = lambda k: float(r[k]) if r[k] not in ("None", "") else 0.0  # noqa: E731
        rows.append(
            {
                "task": r["task"],
                "calls": f("calls"),
                "out": f("out_tok"),
                "newp": max(0.0, f("prompt_sum") - f("cached_sum")),
                "peak": f("peak_ctx"),
                "verif": min(f("verif_s"), 600.0),
            }
        )
    return rows


def simulate(rows, c, tps, a, rng):
    order = rows[:]
    rng.shuffle(order)
    free = [0.0] * c
    spans = []
    for r in order:
        agent = r["out"] / tps + r["newp"] / a.prefill + r["calls"] * (a.tool_s + a.call_overhead_s)
        i = min(range(c), key=lambda k: free[k])
        s = free[i] + a.setup_s
        spans.append((s, s + agent, r["peak"]))
        free[i] = s + agent + r["verif"]
    wall = max(free)
    # KV pressure, sampled every 30 s
    over = at_cap = n = 0
    t = 0.0
    while t < wall:
        live = [a.ctx0 + (min(pk, a.max_model_len) - a.ctx0) * (t - s) / (e - s) for s, e, pk in spans if s <= t < e]
        # --dup: one live context counted twice (a turn whose prefix misses the cache re-prefills a full copy
        # while the old copy is still cached: B's 530K pool thrashed with 2 x ~185K live)
        tot = sum(live) + (max(live) if (a.dup and live) else 0.0)
        over += tot > a.pool
        n += 1
        t += 30
    return wall, over / max(n, 1), [e - s for s, e, _ in spans]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b-tsv", default="/home/ubuntu/bringup/evals_ab/sources/b_full_pertask.tsv")
    ap.add_argument("--tps", default="4:95,6:85,8:78", help="concurrency:decode tok/s per user")
    ap.add_argument("--prefill", type=float, default=3000, help="tok/s for prompt tokens not in the prefix cache")
    ap.add_argument("--tool-s", type=float, default=3.0, help="s per agent step in docker exec + harness")
    ap.add_argument("--call-overhead-s", type=float, default=0.5)
    ap.add_argument("--setup-s", type=float, default=30.0, help="container start per trial (images prebuilt)")
    ap.add_argument("--pool", type=float, default=1150000, help="KV pool, tokens")
    ap.add_argument("--max-model-len", type=float, default=262144)
    ap.add_argument("--dup", action="store_true", help="count the largest live context twice (conservative)")
    ap.add_argument("--ctx0", type=float, default=6000)
    ap.add_argument("--out-scale", type=float, default=1.0, help="output tokens vs B (e.g. 1.5 for xhigh)")
    ap.add_argument("--orders", type=int, default=200)
    a = ap.parse_args()
    rows = load(a.b_tsv)
    for r in rows:
        r["out"] *= a.out_scale
    print(
        f"B per task: out median {st.median(r['out'] for r in rows):.0f} sum {sum(r['out'] for r in rows) / 1e6:.2f}M; "
        f"new prefill median {st.median(r['newp'] for r in rows):.0f} sum {sum(r['newp'] for r in rows) / 1e6:.1f}M; "
        f"calls median {st.median(r['calls'] for r in rows):.0f}; peak ctx median {st.median(r['peak'] for r in rows):.0f}"
    )
    print(
        f"prefill {a.prefill:.0f} tok/s, tool {a.tool_s} s/step, pool {a.pool:.0f}, max_model_len {a.max_model_len:.0f}"
    )
    print(
        "| conc | tok/s/user | wall h (median, p90 over orders) | task agent s median / max | time with live ctx > pool |"
    )
    print("|---|---|---|---|---|")
    for item in a.tps.split(","):
        c, tps = item.split(":")
        c, tps = int(c), float(tps)
        rng = random.Random(1)
        res = [simulate(rows, c, tps, a, rng) for _ in range(a.orders)]
        walls = sorted(w for w, _, _ in res)
        overs = [o for _, o, _ in res]
        ag = res[0][2]
        print(
            f"| {c} | {tps:.0f} | {st.median(walls) / 3600:.1f}, {walls[int(0.9 * len(walls))] / 3600:.1f} | "
            f"{st.median(ag):.0f} / {max(ag):.0f} | {100 * st.mean(overs):.1f}% (p90 order {100 * sorted(overs)[int(0.9 * len(overs))]:.1f}%) |"
        )


if __name__ == "__main__":
    main()
