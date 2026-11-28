#!/usr/bin/env python3
"""VBench read-out of task 908: hf3 against dense per cell and score, from the fasth3-score logs.

A cell trips by the letter when the mean of hf3 over its seeds is under the mean of dense by more than the
range of dense over the same seeds. Cells with a clip not scored yet are printed as open.
"""
import json
import pathlib
import sys

VB = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t908/vb")
CELLS = {
    "hf-6s-text": [f"f158_t2v_s{s}" for s in (0, 1)],
    "hf-6s-image": [f"f158_fl2v_s{s}" for s in (0, 1)],
    "hf-10s-text": [f"f243_t2v_s{s}" for s in (0, 1)],
    "hf-10s-image": [f"f243_fl2v_s{s}" for s in (0, 1)] + [f"f243img_fl2v_s{s}" for s in (2, 3, 4, 5)],
}
DIMS = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness")


def score(tag):
    log = VB / f"{tag}.log"
    lines = [l for l in log.read_text().splitlines() if l.startswith("VB ")] if log.exists() else []
    return json.loads(lines[-1][3:]) if lines else None


for cell, clips in CELLS.items():
    rows = [(c, score(f"{c}_dense"), score(f"{c}_hf3")) for c in clips]
    missing = [c for c, d, h in rows if d is None or h is None]
    if missing:
        print(f"{cell}: open, not scored yet: {', '.join(missing)}")
    rows = [r for r in rows if r[1] and r[2]]
    for dim in DIMS if rows else ():
        dense = [d[dim] for _, d, _ in rows]
        gaps = [h[dim] - d[dim] for _, d, h in rows]
        mean, spread = sum(gaps) / len(gaps), max(dense) - min(dense)
        under = sum(h[dim] < min(dense) for _, _, h in rows)
        flag = "TRIPS" if mean < -spread else "ok"
        print(
            f"{cell} {dim}: hf3-dense mean {mean:+.4f} ({', '.join(f'{g:+.4f}' for g in gaps)}); "
            f"dense range {spread:.4f}; hf3 clips under the lowest dense clip {under}/{len(rows)}; {flag}"
        )
