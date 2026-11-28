"""t893: clip times of both arms per cell, in parts that sum to the clip (per forward x forwards + stages).

This task's cells (and task 875's) come from the driver's results.jsonl through fasth3_ab (steady clips only: not an
arm's first clip, not a process's first two; set-up and the decode's device and joining parts apart). Task 807's
6 s text dense clips have their own record form (time to the first step's end, later steps, time after the last
step), split the same way.
Writes /home/smarton/fasth3/data/t893/time893.json and prints one block per cell.
Usage: time893.py
"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells893 as C  # noqa: E402
import fasth3_ab  # noqa: E402


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []


def mine(recs, arm_forwards):
    out = {}
    # steady() first, on the whole process's records: it drops by position in the process and in the arm block
    kept = [r for r in fasth3_ab.steady(recs) if r.get("forwards") == arm_forwards and not r.get("k")]
    if not kept:
        return None
    parts = [dict(fasth3_ab.split(r), clip=r["wall_s"]) for r in kept]
    mean = {k: statistics.mean(p[k] for p in parts) for k in parts[0]}
    later = sum((ls for r in kept for _, ls in fasth3_ab.stage_forwards(r)), [])
    fwd = statistics.median(later)
    out = dict(
        clips=len(kept), seeds=[r["seed"] for r in kept], clip=mean.pop("clip"), forward_ms=1000 * fwd, forwards=arm_forwards,
        parts=mean, clip_min=min(p["clip"] for p in parts), clip_max=max(p["clip"] for p in parts),
        residue=statistics.mean(p["clip"] for p in parts) - sum(mean.values()), jobs=sorted({str(r.get("job")) for r in kept}),
        load=[min(r.get("load1", 0) for r in kept), max(r.get("load1", 0) for r in kept)],
    )
    return out


def theirs807(recs, arm_forwards):
    kept = [r for r in recs if r.get("kind") == "timed"]
    if not kept:
        return None
    fwd = statistics.median(sum((r["step_ms"] for r in kept), [])) / 1000.0
    parts = []
    for r in kept:
        steps = sum(r["step_ms"]) / 1000.0
        parts.append({
            "before the forwards and set-up": r["to_step1_s"] - fwd, "forwards": fwd + steps,
            "after the forwards (audio and video decode)": r["after_denoise_s"],
            "other": r["wall_s"] - r["to_step1_s"] - steps - r["after_denoise_s"], "clip": r["wall_s"],
        })
    mean = {k: statistics.mean(p[k] for p in parts) for k in parts[0]}
    return dict(
        clips=len(kept), seeds=[r["seed"] for r in kept], clip=mean.pop("clip"), forward_ms=1000 * fwd, forwards=arm_forwards, parts=mean,
        clip_min=min(p["clip"] for p in parts), clip_max=max(p["clip"] for p in parts), residue=0.0, jobs=["task 807"], load=None,
    )


out = {}
for c in C.cells():
    rows = {}
    for f in C.ARMS:
        recs = load(c["results"][f])
        if not recs:
            continue
        row = theirs807(recs, f) if "step_ms" in recs[0] else mine(recs, f)
        if row:
            rows[str(f)] = row
    out[c["id"]] = rows
    if rows:
        print(f"{c['id']} ({c['title']}; {c['source']})")
    for f, r in rows.items():
        parts = ", ".join(f"{k} {v:.2f}" for k, v in r["parts"].items() if abs(v) >= 0.005)
        print(f"  {f} forwards: clip {r['clip']:.2f} s ({r['clip_min']:.2f}-{r['clip_max']:.2f}, {r['clips']} clips), {r['forward_ms']:.0f} ms a forward; "
              f"{f} x {r['forward_ms'] / 1000:.3f} = {int(f) * r['forward_ms'] / 1000:.2f} s; parts: {parts}; residue {r['residue']:+.3f} s")
    if len(rows) == 2:
        print(f"  4 forwards saves {rows['8']['clip'] - rows['4']['clip']:.2f} s a clip")
tmp = C.R / "time893.json.tmp"
tmp.write_text(json.dumps(out, indent=1))
tmp.rename(C.R / "time893.json")
