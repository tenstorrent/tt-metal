#!/usr/bin/env python3
"""t1427: the VBench rows of the 18 clips (list vb1427, logs RES/vb/<clip>.log, one `VB {json}` line each) as a table:
per scene and seed D, L and T, arm minus D, the mean of arm minus D per scene and over both scenes, and where rule
(ii)'s number stands (imaging_quality: -0.010 or lower is a miss only if the look also shows the arm visibly softer;
-0.005 or above holds; between, the look decides). Reads only; prints the table and writes RES/table-vb.txt.
Stdlib only. usage: vbrows1427.py [--no-write]"""
import json
import os
import sys

RES = "/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07"
SCENES = {"motion": "mo-mot", "hedgehog": "hh-hht"}
ARMS = {"D": "f4-eu", "L": "f4-lr", "T": "f3r1-2e"}
SEEDS = (44, 42, 43)
DIMS = ("imaging_quality", "subject_consistency", "background_consistency")


def find(obj, key):
    """the first number stored under `key` anywhere in a nested json value"""
    if isinstance(obj, dict):
        v = obj.get(key)
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], (int, float)):
            return float(v[0])
        for w in obj.values():
            r = find(w, key)
            if r is not None:
                return r
    elif isinstance(obj, (list, tuple)):
        for w in obj:
            r = find(w, key)
            if r is not None:
                return r
    return None


def row(prefix, tok, seed):
    path = f"{RES}/vb/{prefix}-10-{tok}-s{seed}-raw.log"
    if not os.path.exists(path):
        return None
    last = None
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("VB "):
                last = line[3:]
    if last is None:
        return None
    try:
        data = json.loads(last)
    except ValueError:
        return None
    out = {}
    for d in DIMS:
        v = find(data, d)
        if v is not None and v > 1.5:  # a 0-100 scale: the rule's numbers are on 0-1
            v /= 100.0
        out[d] = v
    return out


def stand(mean):
    if mean is None:
        return "not scored"
    if mean <= -0.010:
        return "at or under -0.010: a miss if the look shows the arm visibly softer"
    if mean >= -0.005:
        return "holds (-0.005 or above)"
    return "between -0.010 and -0.005: the look decides"


def main():
    lines, scored, deltas = [], 0, {}
    for scene, prefix in SCENES.items():
        lines.append(f"scene {scene}: VBench rows (0-1), D / L / T, then arm minus D")
        for seed in SEEDS:
            rows = {a: row(prefix, tok, seed) for a, tok in ARMS.items()}
            scored += sum(1 for r in rows.values() if r)
            for d in DIMS:
                vals = {a: (rows[a] or {}).get(d) for a in ARMS}
                txt = " / ".join("none" if vals[a] is None else f"{vals[a]:.4f}" for a in ARMS)
                dl = []
                for a in ("L", "T"):
                    if vals[a] is None or vals["D"] is None:
                        dl.append(f"{a}-D none")
                    else:
                        dv = vals[a] - vals["D"]
                        deltas.setdefault((scene, a, d), []).append(dv)
                        dl.append(f"{a}-D {dv:+.4f}")
                lines.append(f"  s{seed} {d}: {txt} | {', '.join(dl)}")
        for a in ("L", "T"):
            for d in DIMS:
                v = deltas.get((scene, a, d), [])
                m = sum(v) / len(v) if v else None
                tail = f" -> rule (ii): {stand(m)}" if d == "imaging_quality" else ""
                lines.append(f"  mean {a}-D {d} ({len(v)} pairs): " + ("none" if m is None else f"{m:+.4f}") + tail)
    lines.append("both scenes")
    for a in ("L", "T"):
        v = [x for s in SCENES for x in deltas.get((s, a, "imaging_quality"), [])]
        m = sum(v) / len(v) if v else None
        lines.append(f"  mean {a}-D imaging_quality ({len(v)} pairs): " + ("none" if m is None else f"{m:+.4f}")
                     + f" -> rule (ii): {stand(m)}")
    lines.append(f"clips scored: {scored} of 18")
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if "--no-write" not in sys.argv[1:]:
        tmp = f"{RES}/table-vb.txt.tmp"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, f"{RES}/table-vb.txt")
    return 0 if scored == 18 else 3


if __name__ == "__main__":
    sys.exit(main())
