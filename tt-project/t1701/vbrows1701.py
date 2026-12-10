#!/usr/bin/env python3
"""VBench rows of TT Console's LightX2V clips (task 1701), beside the Flash stock rows of task 1693's VBENCH.txt.

  python3 -I vbrows1701.py [<out file>] [<wall seconds of the list>]
      default out: tt-project/t1701/rows/VBENCH-TTC.txt beside this script

Reads the `VB {json}` lines fasth3-score wrote for list vb-1701 (text only) and copies arm A's rows from the look
folder's VBENCH.txt as they stand. A row whose log has no VB line reads `-` and is listed under the table.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VB = Path("/home/smarton/fasth3/data/t1701/vb")
STOCK = Path("/home/smarton/fasth3/private/flash-look-1210/rows/VBENCH.txt")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "rows" / "VBENCH-TTC.txt"
WALL = sys.argv[2] if len(sys.argv) > 2 else None
SEEDS = (44, 42, 43)
LABEL = "ttc-lightx2v"
PARTS = (("fast", ("subject_consistency", "background_consistency", "imaging_quality")),
         ("ms", ("motion_smoothness",)), ("dd", ("dynamic_degree",)))
DIMS = [  # name in the VB line, column title: the columns and order of VBENCH.txt
    ("imaging_quality", "imaging quality"),
    ("motion_smoothness", "motion smoothness"),
    ("subject_consistency", "subject consist."),
    ("background_consistency", "background consist."),
    ("dynamic_degree", "dynamic degree"),
]

HEAD = """\
VBench rows: TT Console's LightX2V clips beside Flash stock, 10 s text 1344x768, seeds 44, 42 and 43 (FastH3 task 1701)

Label of the TT Console rows: another model (LightX2V), text only, same prompt and seeds.
These are TT Console's delivered mp4s, not raw exports: the files as the service handed them out, scored as
delivered with no re-encode and no resize. Fetched 07:37-07:38 EST on 2026-12-10 (the times of the three files in
the chat run's folder flash-look, ttc-text-s44.mp4, ttc-text-s42.mp4 and ttc-text-s43.mp4).
The Flash stock rows are arm A of VBENCH.txt in this folder, copied as they stand (task 1693; HyperFlow Flash,
6 forwards, tree ltx-rt d9649bb06011). Same prompt (README.txt) and the same seed numbers, but the two models draw
different pictures from them: no pair here is the same scene.

Scoring: list vb-1701 through fasth3-score on the Beanfield CPU host yyz2-c31u02, with the dimensions of task
1693's list vb-1693: three parts a clip (subject consistency + background consistency + imaging quality; motion
smoothness; dynamic degree). Higher is better in every column.

The two encodes (ffprobe; all are 1344x768, 243 frames, 24 fps, H.264, yuv420p, 10.125 s):
  TT Console, as delivered and as scored:
    H.264 High with B-frames (x264 core 163, crf 23, bframes=3, me=dia subme=1), no colour tags,
    with AAC stereo audio 32 kHz at 192 kb/s, muxer Lavf58.76.100
    seed 44: video 3.512 Mb/s, file 4,697,587 bytes
    seed 42: video 3.583 Mb/s, file 4,788,405 bytes
    seed 43: video 3.683 Mb/s, file 4,915,565 bytes
  Flash stock, as scored (the `-raw.mp4` export of each clip's decoded frames, as VBENCH.txt says):
    H.264 High, no B-frames (x264 core 163, crf 17, bframes=0, me=hex subme=2), tagged bt709 primaries and
    transfer, smpte170m matrix, tv range, no audio, muxer Lavf58.76.100
    seed 44: video 7.542 Mb/s, file 9,547,661 bytes
    seed 42: video 7.594 Mb/s
    seed 43: video 6.623 Mb/s
  Flash stock, the clip of this folder (clips/A-stock-s44.mp4, the one on the page; not the file scored):
    H.264 Constrained Baseline (x264 core 165, crf 20, no B-frames), no colour tags, video 7.769 Mb/s,
    AAC stereo audio 32 kHz at 128 kb/s, file 10,002,530 bytes, muxer Lavf62.12.101
So the TT Console rows come from a file at about half the video bit rate of the Flash file scored (crf 23 against
crf 17), and with B-frames.
"""

TAIL = """\
Rows only: this table calls neither side better.
What the two encodes alone could explain: a lower imaging quality on the TT Console side. That column scores each
decoded frame, and a crf 23 file with B-frames carries more compression loss than a crf 17 file without; how much of
a difference in it is the encode and how much the model was not measured here (it would take our raw export encoded
with TT Console's settings and scored again). Smaller differences in motion smoothness and in the two consistency
columns can come from the encode too, since B-frames change quality from frame to frame. Dynamic degree is read
from optical flow over the whole clip and the encode should not move it.
"""


def scores(seed):
    out, missing = {}, []
    for part, dims in PARTS:
        p = VB / f"{LABEL}-s{seed}-{part}.log"
        got = {}
        if p.exists():
            for ln in p.read_text(errors="replace").splitlines():
                if ln.startswith("VB "):
                    try:
                        got.update({k: v for k, v in json.loads(ln[3:]).items() if k != "tag"})
                    except ValueError:
                        pass
        for d in dims:
            if isinstance(got.get(d), (int, float)):
                out[d] = float(got[d])
            else:
                missing.append((d, p))
    return out, missing


def stock_rows():
    """Arm A's cells of VBENCH.txt, as text: {"44": [five cells], ..., "mean": [...]} (first table only)."""
    rows = {}
    for ln in STOCK.read_text().splitlines():
        if ln.startswith("Against stock"):
            break
        f = ln.split()
        if len(f) == 7 and f[0] == "A" and f[1] not in rows:
            rows[f[1]] = f[2:]
    return rows


def line(seed, side, cells):
    return f"{seed:<5}{side:<38}" + "".join(f"{c:>21}" for c in cells)


def main():
    stock = stock_rows()
    lines = [HEAD]
    lines.append(line("seed", "side", [t for _, t in DIMS]))
    sums, n, gaps = {d: 0.0 for d, _ in DIMS}, {d: 0 for d, _ in DIMS}, []
    for seed in SEEDS:
        sc, missing = scores(seed)
        cells = []
        for d, _ in DIMS:
            if d in sc:
                cells.append(f"{sc[d]:.4f}")
                sums[d] += sc[d]
                n[d] += 1
            else:
                cells.append("-")
        gaps += [(seed, d, p) for d, p in missing]
        lines.append(line(seed, "TT Console LightX2V, delivered mp4", cells))
        lines.append(line(seed, "Flash stock (arm A), raw export", stock.get(str(seed), ["-"] * 5)))
    lines.append(line("mean", "TT Console LightX2V, delivered mp4",
                      [f"{sums[d] / n[d]:.4f}" if n[d] == len(SEEDS) else "-" for d, _ in DIMS]))
    lines.append(line("mean", "Flash stock (arm A), raw export", stock.get("mean", ["-"] * 5)))
    lines.append("")
    lines.append("TT Console minus Flash stock, same seed number (not the same scene; below 0 = TT Console lower):")
    for seed in SEEDS:
        sc, st = scores(seed)[0], stock.get(str(seed), [])
        lines.append(line(seed, "", [f"{sc[d] - float(st[i]):+.4f}" if d in sc and i < len(st) else "-"
                                     for i, (d, _) in enumerate(DIMS)]))
    lines.append("")
    if gaps:
        lines.append("Not scored (the cell reads -):")
        for seed, d, p in gaps:
            why = "its log has no VB line" if p.exists() else "its log is missing"
            lines.append(f"  seed {seed} {d}: {why} ({p})")
        lines.append("")
    else:
        lines.append("All 9 parts scored (3 clips x 3 parts)" + (f"; the list took {WALL} s of wall time." if WALL else "."))
        lines.append("")
    lines.append(TAIL)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print("\n".join(lines[1:-1]))
    print(f"wrote {OUT}; {len(gaps)} cell(s) not scored")
    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main())
