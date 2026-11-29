"""t1007: the verdict numbers of a label's cell in a few lines (the files fastq1007.sh writes under post/).
  python3 -I summ1007.py [--line] <label>...     --line: one line a label, for a note
Per label: clip seconds dense -> Sol, the three fast VBench means dense -> Sol with the worst seed's change, the
background ratio Sol over dense per seed (- where a seed has no textured static background) and the audio summary."""
import glob
import json
import os
import re
import sys

P = "/home/smarton/fasth3/data/t1007/post"
T = "/home/smarton/fasth3/tt-metal/tt-project/t1007"
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")


def cell_of(label):
    try:
        return re.sub(r"^[a-z,]*=([^/;]*).*", r"\1", open(f"{T}/{label}.plan").readline().strip())
    except OSError:
        return "?"


def table(label):
    out = {}
    try:
        lines = [l for l in open(f"{P}/{label}.table.txt") if l.startswith("|")]
    except OSError:
        return out
    head = [c.strip() for c in lines[0].strip().strip("|").split("|")]
    for l in lines[2:]:
        row = dict(zip(head, [c.strip() for c in l.strip().strip("|").split("|")]))
        out[row.get("arm")] = row
    return out


def vbench(label):
    rows = {}
    for f in glob.glob(f"{P}/vb/{label}.*.fast.log"):
        for line in open(f, errors="replace"):
            if line.startswith("VB "):
                r = json.loads(line[3:])
                rows[r["tag"].split(".")[-1]] = r
    return rows


def summary(label):
    t, v = table(label), vbench(label)
    done = open(f"{P}/{label}.fast.done").read().strip() if os.path.exists(f"{P}/{label}.fast.done") else "not yet"
    clip = " -> ".join(t.get(a, {}).get("clip s", "?") for a in ("dense", "sol")) + " s"
    fwd = "ms per forward " + " | ".join(t.get(a, {}).get("ms per forward", "?") for a in ("dense", "sol"))
    seeds = sorted({k.split("_s")[1] for k in v if "_s" in k})
    pairs = [s for s in seeds if f"dense_s{s}" in v and f"sol_s{s}" in v]
    vb = []
    for d in DIMS:
        if not pairs:
            break
        a = sum(v[f"dense_s{s}"][d] for s in pairs) / len(pairs)
        b = sum(v[f"sol_s{s}"][d] for s in pairs) / len(pairs)
        worst = min(v[f"sol_s{s}"][d] - v[f"dense_s{s}"][d] for s in pairs)
        vb.append(f"{d.split('_')[0]} {a:.3f} -> {b:.3f} (worst seed {worst:+.3f})")
    vbs = (f"VBench means over {len(pairs)} seed pair(s): " + ", ".join(vb)) if vb else "VBench: no pair scored"
    bg = []
    try:
        for l in open(f"{P}/{label}.bg.jsonl"):
            r = json.loads(l)
            bg.append(f"{r['ratio_mean']:.2f}" if r.get("valid") and r.get("ratio_mean") is not None else "-")
    except (OSError, ValueError):
        pass
    bgs = "background ratio " + (", ".join(bg) if bg else "not measured")
    audio = ""
    try:
        audio = [l.strip() for l in open(f"{P}/{label}.audio.log") if l.strip().startswith("sol:")][-1]
    except (OSError, IndexError):
        audio = "audio not measured"
    return label, cell_of(label), done, clip, fwd, vbs, bgs, audio


for label in [a for a in sys.argv[1:] if a != "--line"]:
    label, cell, done, clip, fwd, vbs, bgs, audio = summary(label)
    if "--line" in sys.argv:
        print(f"{label} ({cell}): clip {clip}; {vbs}; {bgs}; audio {audio}")
    else:
        print(f"{label} {cell} (fast.done: {done})\n  clip {clip}; {fwd}\n  {vbs}\n  {bgs}\n  audio {audio}")
