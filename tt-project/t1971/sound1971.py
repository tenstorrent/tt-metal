#!/usr/bin/env python3
"""Task 1971: the sound rows of the re-read jobs (j17, j18, j19), read on the project host from the tracks each job
wrote (no clip is copied anywhere). The measures are pic1971.py's own track() and sound(), so a line here equals the
first read's line.

usage: tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1971/sound1971.py <job> [<job> ...]

Per cell of out/<job> (audio-<cell>-<off|on>-s<seed>.npy), per seed: gated LUFS off and on, on - off (the written line:
1 LU a seed; 1.5 LU is 1.5 times the bar), peak, clip share, the pair's sound cosine. Beside it, where the first read's
job has the same seed (cell name without the trailing s, or that name + n for seeds 45-50): on - off there (first-pass
sound on tree 02551066d492), and the picture check: this job's picture keys (ykeys) against the first read's, side by
side, which must be equal since the head changes the returned sound only.
Writes read/<cell>/sound-<cell>.jsonl and prints one 'ROWS' line a cell. A cell with seeds missing is printed as partial.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boxsound1971 import NAME as BOXROWS, ysha  # noqa: E402
from pic1971 import sound, track  # noqa: E402

D = Path("/home/smarton/fasth3/data/t1971")
BAR = 1.0


def old_file(kind, cell, side, seed):
    base = cell[:-1]
    for c in (base, base + "n"):
        hit = sorted(glob.glob(str(D / "out" / "j*" / ("%s-%s-%s-s%d.npy" % (kind, c, side, seed)))))
        hit = [h for h in hit if "/out/j17/" not in h and "/out/j18/" not in h and "/out/j19/" not in h]
        if hit:
            return Path(hit[0])
    return None


def cos(a, b):
    k = min(a.size, b.size)
    return float(a[:k] @ b[:k] / (np.linalg.norm(a[:k]) * np.linalg.norm(b[:k]) + 1e-12))


def keys_same(a, b):
    if a is None or b is None or not a.exists() or not b.exists():
        return None
    x, y = np.load(str(a)), np.load(str(b))
    return bool(x.shape == y.shape and np.array_equal(x, y))


def read_cell(job, cell):
    """A pair's row from its two sound tracks here, or, when they stayed on the lane box, from the row boxsound1971.py
    made of them there (update of 17:02 PST 12-16); the first read and the old picture keys are read here either way."""
    O = D / "out" / job
    box = {}
    if (O / BOXROWS).exists():
        box = {r["seed"]: r for r in map(json.loads, open(O / BOXROWS)) if r["cell"] == cell}
    here = {int(m.group(1)) for f in O.glob("audio-%s-off-s*.npy" % cell) if (m := re.search(r"-s(\d+)\.npy$", f.name))}
    rows = []
    for s in sorted(here | set(box)):
        f = {side: O / ("audio-%s-%s-s%d.npy" % (cell, side, s)) for side in ("off", "on")}
        if f["off"].exists() and f["on"].exists():
            x = {side: track(f[side]) for side in f}
            m = {side: sound(x[side]) for side in x}
            row = {"cell": cell, "job": job, "seed": s, "off": m["off"], "on": m["on"], "cosine": round(cos(x["off"], x["on"]), 5)}
            b = None
        elif s in box:
            b = box[s]
            m = {side: b[side] for side in f}
            row = {"cell": cell, "job": job, "seed": s, "off": m["off"], "on": m["on"], "cosine": b["cosine"], "read_on": "box"}
        else:
            continue
        if m["off"]["lufs"] is not None and m["on"]["lufs"] is not None:
            row["d_lufs"] = round(m["on"]["lufs"] - m["off"]["lufs"], 2)
        old = {side: old_file("audio", cell, side, s) for side in f}
        if old["off"] and old["on"]:
            mo = {side: sound(track(old[side])) for side in old}
            if mo["off"]["lufs"] is not None and mo["on"]["lufs"] is not None:
                row["d_lufs_first_read"] = round(mo["on"]["lufs"] - mo["off"]["lufs"], 2)
            row["lufs_first_read"] = {side: mo[side]["lufs"] for side in mo}
        row["keys_equal"] = {}
        for side in f:
            k, o = O / ("ykeys-%s-%s-s%d.npy" % (cell, side, s)), old_file("ykeys", cell, side, s)
            if k.exists() or b is None or not b["ykeys"].get(side) or o is None:
                row["keys_equal"][side] = keys_same(k, o)
            else:
                row["keys_equal"][side] = bool(ysha(o) == b["ykeys"][side])
        rows.append(row)
    return rows


def line(cell, rows, done):
    d = [(r["seed"], r["d_lufs"]) for r in rows if "d_lufs" in r]
    if not d:
        return "ROWS %s: no pair yet" % cell
    worst = max(d, key=lambda t: abs(t[1]))
    over = [(s, v) for s, v in d if abs(v) > BAR]
    real = [(s, v) for s, v in d if abs(v) >= 1.5 * BAR]
    first = [(r["seed"], r["d_lufs_first_read"]) for r in rows if "d_lufs_first_read" in r]
    eq = {side: [r["keys_equal"][side] for r in rows] for side in ("off", "on")}
    part = "" if done else " (partial: the cell is not done)"
    out = "ROWS %s%s: seeds %s; gated LUFS on - off a seed: %s; worst %+.2f LU (seed %d) against 1 LU a seed: %s" % (
        cell, part, " ".join(str(s) for s, _ in d), " ".join("%+.2f" % v for _, v in d), worst[1], worst[0],
        "pass" if not over else "%d seed(s) over (%s), %d at 1.5 times the bar or more" % (
            len(over), ", ".join("s%d %+.2f" % t for t in over), len(real)))
    out += "; sound cosine off against on min %.4f; peak max off %.3f, on %.3f; clip share max off %.1e, on %.1e" % (
        min(r["cosine"] for r in rows), max(r["off"]["peak"] for r in rows), max(r["on"]["peak"] for r in rows),
        max(r["off"]["clip_share"] for r in rows), max(r["on"]["clip_share"] for r in rows))
    if first:
        out += "; first read (first-pass sound) on - off: %s" % " ".join("s%d %+.2f" % t for t in first)
    for side in ("off", "on"):
        known = [e for e in eq[side] if e is not None]
        out += "; picture keys %s against the first read: %d of %d equal" % (side, sum(known), len(known)) if known else ""
    return out


def main():
    for job in sys.argv[1:]:
        O = D / "out" / job
        loads = [json.loads(l) for l in open(O / "rows.jsonl") if '"row": "load"' in l] if (O / "rows.jsonl").exists() else []
        if loads:
            print("LOAD %s: refine_sound %s" % (job, json.dumps(loads[-1].get("refine_sound"))))
        cells = {m.group(1) for f in O.glob("audio-*-off-s*.npy") if (m := re.match(r"audio-(.+)-off-s\d+\.npy$", f.name))}
        if (O / BOXROWS).exists():
            cells |= {json.loads(l)["cell"] for l in open(O / BOXROWS)}
        cells = sorted(cells)
        for cell in cells:
            rows = read_cell(job, cell)
            R = D / "read" / cell
            R.mkdir(parents=True, exist_ok=True)
            tmp = R / (".sound-%s.jsonl.new" % cell)
            tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
            tmp.rename(R / ("sound-%s.jsonl" % cell))
            print(line(cell, rows, (O / ("done-" + cell)).exists()))


if __name__ == "__main__":
    main()
