# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-81 gain record from two ``run_mtp_v2.py g3`` logs (flag off / on): ``python gain_record.py OFF.log ON.log --key commit_us --programs-removed 119 --B 4 --est-us 1300``.
Prints one JSON line in the absorb_insitu.py format: saved_us, programs_removed, product_us (x 5.3 us), ratio (merge gate >= 0.5, or explained)."""

import argparse
import json

FLOOR_US = 5.3


def last(path, key, ev="g3"):
    vals = []
    for line in open(path):
        line = line.strip()
        if line.startswith("{") and f'"ev": "{ev}"' in line:
            vals.append(json.loads(line)[key])
    if not vals:
        raise SystemExit(f"{path}: no g3 line with {key}")
    return vals[-1]


ap = argparse.ArgumentParser()
ap.add_argument("off")
ap.add_argument("on")
ap.add_argument("--key", default="commit_us")
ap.add_argument(
    "--ev",
    default="g3",
    help="g3 (typical accept, alpha 0.75) or g3_all_reject (the worst case of the batched program)",
)
ap.add_argument("--programs-removed", type=int, required=True)
ap.add_argument("--B", type=int, default=4)
ap.add_argument("--est-us", type=float, default=0.0)
a = ap.parse_args()
off, on = last(a.off, a.key, a.ev), last(a.on, a.key, a.ev)
saved, product = off - on, a.programs_removed * FLOOR_US
print(json.dumps(dict(
    ev="gain", accept=a.ev, B=a.B, key=a.key, replay_us_off=off, replay_us_on=on, saved_us=round(saved, 1), programs_removed=a.programs_removed,
    product_us=round(product, 1), ratio=round(saved / product, 2) if product else None, est_saved_us=a.est_us,
    est_ratio=round(saved / a.est_us, 2) if a.est_us else None,
)))  # fmt: skip
