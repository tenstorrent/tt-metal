# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t960: judge the one-worker 12-shape check over its results files and print the numbers for sulphur. CPU only.

Run: python3 -I tt-project/t960/judge960.py <results.jsonl> [<results.jsonl> ...]
Passes (last line `cells: PASS`, exit 0) only when every request of every file ran, every served request added no
program, captured no trace, gave full frames, kept free L1 at or above its level after that process's warm-up and
ran the preset's forwards (3 dense, the rest sparse), and the files together served all 12 shapes at 4 and 8 steps.
"""
import json
import sys

FULL = {107: 4, 158: 6, 243: 10, 362: 15}
DENSE = {4: "ddds", 8: "dddsssss"}
KIND = {"r": "r2v", "t": "t2v", "i": "i2v"}


def low(x):
    return min(x) if isinstance(x, (list, tuple)) else x


bad, cells, warm, frees = [], {}, {}, []
for path in sys.argv[1:]:
    floor = None  # free L1 after this process's last warm-up request
    for r in (json.loads(line) for line in open(path) if line.strip()):
        if r.get("phase") == "up":
            continue
        tag = r["tag"]
        if "wall_s" not in r or "error" in r:
            bad.append(f"{tag}: {str(r.get('skipped') or r.get('error'))[:120]}")
            continue
        free, key = low(r["l1"]["free"]), f"{FULL.get(r['frames'], r['frames'])}{r['kind'][0]}"
        if r["phase"] == "warm":
            floor = free
            warm.setdefault(key, r["wall_s"])
            continue
        fo, why = r.get("frames_out"), []
        if r["programs_added"]:
            why.append(f"{r['programs_added']} programs added")
        if r["traces_added"]:
            why.append(f"{r['traces_added']} traces captured at request time")
        if not fo or fo[0] != r["frames"] or fo[1] != r["frames"]:
            why.append(f"frames {fo} of {r['frames']}")
        if floor is None or free < floor:
            why.append(f"free L1 {free}, {floor} after warm-up")
        if r.get("dense") != DENSE.get(r["forwards"]):
            why.append(f"forwards {r.get('dense')}")
        if why:
            bad.append(f"{tag}: " + ", ".join(why))
        cells[(key, r["forwards"])] = r["wall_s"]
        frees.append(free)
want = [(f"{s}{k}", n) for s in (15, 10, 6, 4) for k in "rti" for n in (4, 8)]
bad += [f"{key}{n}: not served" for key, n in want if (key, n) not in cells]
f = lambda v: f"{v:.1f}" if isinstance(v, float) else "-"
print("Per shape, warm-up s / clip s at 4 steps / at 8 steps (render time in the process, Mystic v1tm, ref2va "
      "pipeline, H3_SOL_ATTN=1, one process):")
for s in (15, 10, 6, 4):
    print(f"{s} s: " + ", ".join(f"{KIND[k]} {f(warm.get(f'{s}{k}'))}/{f(cells.get((f'{s}{k}', 4)))}/"
                                 f"{f(cells.get((f'{s}{k}', 8)))}" for k in "rti"))
print(f"Served requests: {len(cells)} of 24 shape-step cells, each with 0 programs added, 0 traces captured, full "
      f"frames; free L1 {min(frees) if frees else '-'} B on the tightest bank, unchanged since warm-up."
      if not bad else "Served requests: see the failures below.")
print("cells: " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)))
sys.exit(1 if bad else 0)
