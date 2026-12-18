# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate the request concurrency compatible with a 3000 s SWE task limit.

Use only measured response times and token counts. No prompt or reply content
is needed. Scale the anchored mean rates by observed 4K rates across builds.
"""

import argparse
import json
from pathlib import Path


def read_points(log):
    rates = {}
    for line in log.open():
        if not line.startswith("served {"):
            continue
        d = json.loads(line[7:])
        if d["output"] != 128:
            continue
        key = d["batch"], d["length"]
        if key in rates:
            raise ValueError(f"Ambiguous rate at {key}")
        rates[key] = d
    return rates


def estimate(
    anchor,
    candidate,
    *,
    requests=139,
    prompt=6482810,
    hits=6312320,
    generated=58152,
    elapsed=1465.22,
    first=1.8611,
    user=77.23,
):
    """Anchor by default to the 4b7a2a12817 short pair. No overlap credit for tools."""
    generation = (generated - requests) / user
    other = (elapsed - generation - requests * first) / 2
    if not (other >= 0 and 0 < hits < prompt and generated > requests):
        raise ValueError("Inconsistent timings or usage counters")
    ref = anchor[1, 4096]
    prompt_rate = (prompt - hits) / (requests * first) * ref["ttft"] / candidate[1, 4096]["ttft"]
    miss = 1 - hits / prompt
    shapes = {
        "recipe": (13000, 30000),
        "short_mean": (generated / 2, (prompt - hits) / 2),
        "p90_inputs": (33000, 4e6 * miss),
        "hard_p90_inputs": (46000, 5.6e6 * miss),
    }
    for users in (1, 2, 4, 8, 16):
        length = next((n for n in (4096, 128) if (users, n) in candidate), None)
        if length is None:
            continue
        per_user = user * candidate[users, length]["user"] / anchor[1, length]["user"]
        d = dict(
            users=users, measured_length=length, decode_per_user=round(per_user, 2), prompt_rate=round(prompt_rate, 2)
        )
        for name, (out, fresh) in shapes.items():
            # The scheduler services every user's prefill in the same time
            # budget. Charge serial prefill and batched decode separately.
            seconds = out / per_user + users * fresh / prompt_rate
            d[name + "_task_s"] = round(seconds + other)
            if name in ("recipe", "short_mean"):
                d[name + "_model_h"] = round(seconds * 100 / users / 3600, 2)
                d[name + "_wall_h"] = round((seconds + other) * 100 / users / 3600, 2)
        yield d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("anchor", type=Path, help="4b7a2a12817 served log")
    ap.add_argument("candidate", type=Path)
    args = ap.parse_args()
    for point in estimate(read_points(args.anchor), read_points(args.candidate)):
        print(json.dumps(point))
