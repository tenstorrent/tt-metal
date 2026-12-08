"""Task 1473: per-run stage table and the per-cell conclusion, from the author's own bench records.

Reads our own result files only (out/<arm>/bench/fl2va.jsonl and ROWS-author.md, both written by our jobs
and rows1473.py). Writes CONCLUSION-author.md and cells.json beside ROWS-author.md.
"decode floor": the lowest video decode of any timed run at that clip length, either arm (the decode is the
same work in both arms: its host-side chunk joining moves with host state, task 851).
"""
import json, re, statistics, sys
from pathlib import Path
R = Path("/home/smarton/fasth3/data/t1473/out")
OUT = Path("/home/smarton/fasth3/private/flash/timings")
HIS = {"sparse": {(5, 1): 4.54, (10, 1): 10.44, (15, 1): 21.14, (5, 2): 5.58, (10, 2): 11.40, (15, 2): 21.33,
                  (5, 3): 6.27, (10, 3): 12.87, (15, 3): 21.57},
       "dense": {(5, 1): 5.80, (10, 1): 13.54, (15, 1): 24.58, (5, 2): 7.06, (10, 2): 14.20, (15, 2): 25.17,
                 (5, 3): 8.09, (10, 3): 15.22, (15, 3): 27.77}}
UC = {1: ("t2v", "from text"), 2: ("fl1", "first keyframe"), 3: ("fl2", "first + last keyframe")}
cells = {}
for arm in ("sparse", "dense"):
    for l in (R / arm / "bench" / "fl2va.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            cells.setdefault((arm, r["duration"], r["use_case"]), []).append(r["stages"])
# load and split per cell, from the rows file
load, split, arm = {}, {}, None
for l in (OUT / "ROWS-author.md").read_text().splitlines():
    if l.startswith("## "):
        arm = l[3:].split()[0]
    m = re.match(r"\| (\w+-\d+) \(.*?\) \| \d+ \|.*?\| x[\d.]+ \| [\d.]+ \| ([\d.]+) \|", l)
    if m and arm:
        load[(arm, m.group(1))] = float(m.group(2))
    m = re.match(r"- (\w+-\d+) \(.*?\): (6 x .*? = [\d.]+ s)", l)
    if m and arm:
        split[(arm, m.group(1))] = m.group(2)
floor = {}
for (arm, d, uc), rs in cells.items():
    floor[d] = min([floor.get(d, 99)] + [s["vae"] for s in rs[-3:]])
med = statistics.median
rows, out = {}, []
for arm in ("dense", "sparse"):
    for d in (5, 10, 15):
        for uc in (1, 2, 3):
            rs = cells[(arm, d, uc)][-3:]
            name = f"{UC[uc][0]}-{d}"
            his = HIS[arm][(d, uc)]
            run = med(s["run"] for s in rs)
            den = [s["denoising"] for s in rs]
            dec = [s["vae"] for s in rs]
            nodec = med(s["run"] - s["vae"] for s in rs)
            adj = nodec + floor[d]
            room = his - nodec  # what his number leaves for the decode, if his other stages took what ours do
            rows[(arm, name)] = dict(arm=arm, cell=name, ours=round(run, 2), his=his, diff=round(run - his, 2), ratio=round(run / his, 2),
                                     load=load.get((arm, name)), denoise=round(med(den), 2), per_forward=None,
                                     decode_runs=[round(x, 2) for x in dec], decode_floor=round(floor[d], 2),
                                     all_but_decode=round(nodec, 2), at_decode_floor=round(adj, 2), diff_at_floor=round(adj - his, 2),
                                     ratio_at_floor=round(adj / his, 2), his_room_for_decode=round(room, 2), split=split.get((arm, name)))
for (arm, name), r in rows.items():
    m = re.match(r"6 x ([\d.]+)", r["split"] or "")
    r["per_forward"] = float(m.group(1)) if m else None

def verdict(r):
    as_meas = "reproduces as measured" if abs(r["ratio"] - 1) <= 0.10 else ("ours slower as measured" if r["ratio"] > 1 else "ours faster as measured")
    dshare = r["ours"] - r["at_decode_floor"]
    rest = r["diff_at_floor"]
    if rest > 0.5:
        where = (f"{rest:+.2f} s stay with the decode at its lowest seen ({r['decode_floor']:.2f} s): they are in the six forwards "
                 f"(6 x {r['per_forward']:.2f} + set-up, denoise stage {r['denoise']:.2f} s) or in what is not known about his box; his number leaves {r['his_room_for_decode']:+.2f} s for the decode")
    elif rest < -0.5:
        where = (f"with the decode at its lowest seen ours is {-rest:.2f} s faster: the forwards (6 x {r['per_forward']:.2f}) are faster than his number allows")
    else:
        where = f"with the decode at its lowest seen ({r['decode_floor']:.2f} s) the difference is {rest:+.2f} s: nothing outside the decode differs by more than 0.5 s"
    return (f"{r['cell']}: ours {r['ours']:.2f} s (host load {r['load']:.0f}) against his {r['his']:.2f}: {r['diff']:+.2f} s, x{r['ratio']:.2f}, {as_meas}. "
            f"Decode in the three runs {', '.join(f'{x:.2f}' for x in r['decode_runs'])} s: {dshare:.2f} s of the median clip is decode above its lowest seen; {where}.")

md = ["# HyperFlow Flash timings with the author's branch on blx04: conclusion per cell (task #1473)", "",
      "His branch 4bf18ea1f153, his bench test and pytest id, 6 forwards, 1344x768, one warm call then 3 timed calls per cell, 0 programs compiled in any timed call.",
      "His box, clock and host load are not known; his sparse setting is not in his committed test (it passes none, so as committed it runs dense); 0.9 is assumed for our sparse arm.",
      "blx04 ran other work during these jobs (host load 25-76 on 32 cores): each row is told with its load, and the video decode (host-side joining of the chunks) took "
      f"{min(min(r['decode_runs']) for r in rows.values()):.2f} to {max(max(r['decode_runs']) for r in rows.values()):.2f} s for the same work. The denoise stage repeated to within "
      f"{max(max(s['denoising'] for s in cells[k][-3:]) - min(s['denoising'] for s in cells[k][-3:]) for k in cells):.2f} s in every cell.",
      f"Lowest decode seen per clip length: " + ", ".join(f"{d} s clip {floor[d]:.2f} s" for d in (5, 10, 15)) + ".", ""]
for arm, title in (("dense", "Dense arm (his test as committed)"), ("sparse", "Sparse arm (his sparse setting assumed 0.9)")):
    md += [f"## {title}", ""] + ["- " + verdict(r) for (a, n), r in rows.items() if a == arm] + [""]
md += ["## Sparse against dense, his table and ours", "",
       "| cell | his sparse / dense | ours, clip at lowest decode | ours, denoise stage |", "|---|---|---|---|"]
for d in (5, 10, 15):
    for uc in (1, 2, 3):
        n = f"{UC[uc][0]}-{d}"
        s, de = rows[("sparse", n)], rows[("dense", n)]
        md.append(f"| {n} | {s['his'] / de['his']:.2f} | {s['at_decode_floor'] / de['at_decode_floor']:.2f} | {s['denoise'] / de['denoise']:.2f} |")
g = rows[("sparse", "fl2-10")]; gd = rows[("dense", "fl2-10")]
md += ["", "## 10 s first + last keyframe against 8.0 s on the device (his code on blx04)", "",
       f"- sparse (0.9 assumed): {g['ours']:.2f} s = {g['split']}; {g['ours'] - 8.0:+.2f} s against 8.0 s. Open cut measured here: the decode at its lowest seen "
       f"({g['decode_floor']:.2f} s) instead of the median run's, {g['ours'] - g['at_decode_floor']:.2f} s; gap left {g['at_decode_floor'] - 8.0:+.2f} s. The denoise stage alone is {g['denoise']:.2f} s.",
       f"- dense: {gd['ours']:.2f} s = {gd['split']}; {gd['ours'] - 8.0:+.2f} s against 8.0 s. The decode at its lowest seen, {gd['ours'] - gd['at_decode_floor']:.2f} s; gap left {gd['at_decode_floor'] - 8.0:+.2f} s. "
       f"The denoise stage alone is {gd['denoise']:.2f} s.",
       "- No other cut is open in this task: it times his code as it is. Cuts in our port are task 1474's."]
md += ["", "## Per run", ""]
for (arm, name), r in rows.items():
    d = int(name.split("-")[1]); uc = {v[0]: k for k, v in UC.items()}[name.split("-")[0]]
    rs = cells[(arm, d, uc)][-3:]
    md.append(f"- {arm} {name}: clip {[round(s['run'], 2) for s in rs]}, denoise {[round(s['denoising'], 2) for s in rs]}, decode {[round(s['vae'], 2) for s in rs]}, split of the median run: {r['split']}")
(OUT / "CONCLUSION-author.md").write_text("\n".join(md) + "\n")
(OUT / "cells.json").write_text(json.dumps({f"{a}:{n}": r for (a, n), r in rows.items()}, indent=1) + "\n")
print("\n".join(md[42:50]))
