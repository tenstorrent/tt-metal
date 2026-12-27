# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate suite wall time on fixed recorded trajectories, without generating requests."""

import argparse
import collections
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def one(out, slow):
    a = load(out / "accounting.json")
    results = load(out / "summary.json")["results"]
    tb = out.name == "terminal"
    observed = a["activity"]["steps_by_active_rows"]
    assert sum(observed.values()) == a["activity"]["decode_steps"]
    # Terminal occurred between other suites, and timed-out HTTP work
    # crossed the interval boundary. Report this as a discrepancy. The
    # serial Terminal estimate uses no concurrent-step interpolation.
    steps = dict(observed)
    delta = a["activity"]["step_count_delta"]
    if delta:
        print(out.name, "measured steps disagree", a["steps"], sum(observed.values()), "delta", delta)
        assert tb and delta < 0
        steps["unobserved"] = -delta
    rows = collections.defaultdict(collections.Counter)
    with (out / "replies.jsonl").open() as src:
        for line in src:
            r = json.loads(line)
            if r["task"] == "probe" or not r.get("usage"):
                continue
            u = r["usage"]
            p, n = u["prompt_tokens"], u["completion_tokens"]
            hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            rows[int(r["task"])].update(calls=1, gen=n, tokenpairs=n * (p + (n - 1) / 2), ix=p - hit, http=r["elapsed"])
    total = sum(rows.values(), collections.Counter())
    assert total["gen"] == a["generation"]
    assert all(r["task"] in rows for r in results)
    assert sum(steps.values()) == a["steps"]
    print(
        out.name,
        "prior",
        round(a["wall_seconds"], 2),
        "s",
        a["generation"],
        "out",
        a["submitted_prompt_tokens"],
        "in",
        "mean ctx",
        round(total["tokenpairs"] / total["gen"]),
        "peak rows",
        max(map(int, observed)),
    )
    # Context-independent active step times (ms). Allow additional sampling,
    # queue or host time in the slower case. Charge four planes of six KV
    # caches, each 256 bytes per token and active row, at 80% and 65% peak.
    base = {1: 7 if slow else 5.2, 2: 8.13, 4: 11.52, 6: 14.50, 8: 17.28, 16: 25}

    def step(n):
        t = base[next(b for b in base if n <= b)]
        return 0.001 * (t + (2.0 if slow and n > 1 else 0.0))

    per_kv = 256 * 4 * 6 / (512e9 * (0.65 if slow else 0.8))
    tps = 1500 if slow else 3000
    prefill = a["submitted_prompt_tokens"] / tps
    kv = total["tokenpairs"] * per_kv
    if not tb:
        decode = sum(num * step(int(k)) for k, num in steps.items()) + kv
        idle = a["activity"]["idle_seconds"]
        estimate = decode + prefill + idle
    # Keep decode concurrency and the fixed token ledger for all suites
    # except Terminal, where the previous four workers will run serially.
    serial = 0
    timed = 0
    tails = []
    for r in results:
        i = r["task"]
        u = rows[i]
        # Build an approximate wall from the previous time outside
        # requests and the cost of the logged requests under one slot.
        # Truncated Terminal trajectories have an unknown suffix. Allow
        # those agents their entire earlier elapsed time in the total.
        span = max(0, r["elapsed"] - u["http"])
        occupied = 1 if tb else a["users"]
        # Approximate per-task cost with full concurrency and full share
        # of equivalent token bandwidth. Elapsed includes verifier time.
        forecast = span + u["gen"] * step(occupied) + u["tokenpairs"] * per_kv * occupied + u["ix"] / tps
        tails.append((forecast, i))
        if tb:
            cap = r["timeout"]
            stopped = (out / str(i) / "timeout").exists()
            serial += forecast
            timed += r["elapsed"] if stopped else forecast
            print(i, "truncated" if stopped else "complete", cap, u["gen"], "remaining", round(cap - forecast), "s")
    if tb:
        estimate = timed
        print("serial logged", round(serial), "timeout extension", round(timed - serial))
    print(
        "slow" if slow else "base",
        "hours",
        round(estimate / 3600, 3),
        "max task incl verifier",
        sorted([(round(t), i) for t, i in tails], reverse=True)[:3],
        "KV seconds charged to logged tokens",
        round(kv),
        "prefill s",
        round(prefill),
    )
    return estimate


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suites", nargs="+", type=Path)
    opts = p.parse_args()
    for slow in (False, True):
        print("est. total h", round(sum(one(o, slow) for o in opts.suites) / 3600, 3))
