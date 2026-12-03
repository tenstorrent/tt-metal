# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Task 1271: the head measures of measure1271.py on task 1238's saved one-pass clips under Euler and under LCM
(same start picture, seed and noise), to tell the sampler apart from the two sizes. Writes rows-lcm.json."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import measure1271 as h  # noqa: E402

L = pathlib.Path("/home/smarton/fasth3/private/lcm-erosmax/clips")
NAMES = ["v1t-ex4s-10-f4-eu", "v1t-ex4s-10-f4-lcm", "v1t-ex4s-10-f6-eu", "v1t-ex4s-10-f6-lcm", "v1t-ex4s-10-f8-eu",
         "v1t-ex4s-10-f8-lcm", "v1tm025-ex4s-10-f8-eu", "v1tm025-ex4s-10-f8-lcm", "v1t-ex4fl-10-f4-eu",
         "v1t-ex4fl-10-f4-lcm"]
rows = {}
for n in NAMES:
    p = L / f"{n}-s44.mp4"
    if not p.exists():
        print(f"{n:28s} not on disk")
        continue
    d = h.one(p, h.FIRST)
    rows[n] = d
    print(f"{n:28s} pulse {d['pulse']:+5.1f}  dy " + " ".join(f"{s[1]:+3d}" for s in d["shift"])
          + "   dx " + " ".join(f"{s[0]:+3d}" for s in d["shift"]))
    print(f"{'':28s} head luma " + " ".join(f"{v:+5.1f}" for v in d["Lh"]))
    sys.stdout.flush()
json.dump(rows, open("/home/smarton/fasth3/private/stream-split/dip/rows-lcm.json", "w"))
