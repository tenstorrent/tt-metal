#!/usr/bin/env python3
"""t793 scoreboard, batched rows: one markdown table from the cells test_t793_alt.py measured.

  python3 tt-project/t793/table793alt.py [root ...]     # default roots: out_exa (exabox) and out_alt (blx04)
A cell is one folder <model>_f<frames>_<task>/<arm>+<arm>/ with a `done` file naming the process (run = job.pid)
whose gens count and how many whole cycles it finished. Both arms of a cell ran interleaved in that one process
(a b, b a, a b), so the two rows of a cell share the node, the model load and the box state. Only timed gens of
that run and of whole cycles are used. Every figure is the median of the reps with the range behind it.
A cell's rows are printed only when its stage differences add up to its clip difference (the check line under
the table shows the sum and the residue); otherwise the cell is listed as not reported with the residue.
"""
import glob
import json
import os
import statistics as st
import sys

ROOTS = sys.argv[1:] or ["/home/smarton/fasth3/data/t793/out_exa", "/home/smarton/fasth3/data/t793/out_alt"]
NV = {243: ("3.73 s (8 B300)", 3.73), 124: ("1.65 s (8 B300)", 1.65), 158: ("2.25 s (interpolated, not published)", 2.25)}
SECS = {243: "10 s", 158: "6 s", 124: "5 s"}
# stage -> value in seconds of one gen; together they are the gen's wall time (sections do not overlap)
STAGES = [
    ("text encode", lambda r: r["encoder_s"] or 0.0),
    ("first-frame VAE encode", lambda r: r["vae_encode_s"] or 0.0),
    ("preamble", lambda r: r["preamble_s"] or 0.0),
    ("first step", lambda r: r["step1_s"] or 0.0),
    ("later steps", lambda r: sum(r["step_ms"]) / 1e3),
    ("denoise tail", lambda r: r["denoise_tail_s"] or 0.0),
    ("VAE decode", lambda r: r["vae_s"] or 0.0),
    ("audio decode", lambda r: r["audio_s"] or 0.0),
    ("other", lambda r: r["other_s"] or 0.0),
]
TOL = 0.03  # s: a cell is reported when |clip difference - sum of stage differences| stays below this


def med(xs, nd=2, scale=1.0):
    xs = [x * scale for x in xs if x is not None]
    if not xs:
        return "-"
    if len(xs) == 1 or max(xs) - min(xs) < 0.5 * 10**-nd:
        return f"{st.median(xs):.{nd}f}"
    return f"{st.median(xs):.{nd}f} ({min(xs):.{nd}f}-{max(xs):.{nd}f})"


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


cells = []
for root in ROOTS:
    for done in sorted(glob.glob(f"{root}/*/*/done")):
        d = json.loads(open(done).read())
        folder = os.path.dirname(done)
        recs = [r for r in load(f"{folder}/results.jsonl") if r["run"] == d["run"] and r["kind"] == "timed" and r["cycle"] < d["cycles"]]
        if not recs:
            continue
        arms = recs[0]["arms"]
        by = {a: [r for r in recs if r["arm"] == a] for a in arms}
        if any(len(v) != d["cycles"] for v in by.values()):
            print(f"skipped {folder}: gens per arm {[len(v) for v in by.values()]} against {d['cycles']} cycles", file=sys.stderr)
            continue
        cells.append(dict(folder=folder, done=d, arms=arms, by=by, r0=recs[0]))

order = {"eros4": 0, "eros8": 1, "hyperflow": 2, "lightx2v": 3, "base": 4}
cells.sort(key=lambda c: (order.get(c["r0"]["model"], 9), -c["r0"]["frames"], c["r0"]["task"], c["arms"][0] != "dense"))
head = ["model", "clip", "request", "arm", "forwards", "reps", "clip wall s"] + [n + (" ms each" if n == "later steps" else " s") for n, _ in STAGES]
head += ["text encode + denoise + VAE decode s", "job", "node"]
print("| " + " | ".join(head) + " |")
print("|" + "---|" * len(head))
checks, dist, bad = [], [], []
for c in cells:
    r0, (a, b) = c["r0"], c["arms"]
    name = f"{r0['model']} {SECS.get(r0['frames'], '?')} {r0['task']}"
    mean = {arm: {n: st.mean(fn(r) for r in c["by"][arm]) for n, fn in STAGES} for arm in (a, b)}
    wall = {arm: st.mean(r["wall_s"] for r in c["by"][arm]) for arm in (a, b)}
    dclip = wall[b] - wall[a]
    diffs = {n: mean[b][n] - mean[a][n] for n, _ in STAGES}
    residue = dclip - sum(diffs.values())
    later = {arm: st.median(st.mean(r["step_ms"]) for r in c["by"][arm]) for arm in (a, b)}
    nlater = len(r0["step_ms"])
    parts = ", ".join(f"{n} {v:+.3f}" for n, v in diffs.items() if abs(v) >= 0.005)
    line = (
        f"- {name}, {a} -> {b} (mean of {c['done']['cycles']} reps each): clip {wall[a]:.3f} -> {wall[b]:.3f} s ({dclip:+.3f} s); "
        f"later steps {later[a]:.0f} -> {later[b]:.0f} ms x {nlater} = {(later[b] - later[a]) * nlater / 1e3:+.3f} s expected; "
        f"stage differences: {parts}; sum {sum(diffs.values()):+.3f} s, residue {residue:+.3f} s"
    )
    if abs(residue) > TOL:
        bad.append(line + " -> NOT REPORTED: the stages do not add up to the clip")
        continue
    checks.append(line)
    for arm in (a, b):
        g = c["by"][arm]
        row = [r0["model"], f"{SECS.get(r0['frames'], '?')} ({r0['frames']} f)", r0["task"], arm, str(g[0]["steps"] - 1), str(len(g)), med([r["wall_s"] for r in g])]
        for n, fn in STAGES:
            row.append(med([st.mean(r["step_ms"]) for r in g], 0) if n == "later steps" else med([fn(r) for r in g]))
        core = [(r["encoder_s"] or 0.0) + (r["denoising_s"] or 0.0) + (r["vae_s"] or 0.0) for r in g]
        misses = sum(sum((r.get("cache_misses") or {}).values()) for r in g)
        row += [med(core), ",".join(sorted({str(r["job"]) for r in g})), g[0]["box"] + (f"; program-cache misses in timed reps: {misses}" if misses else "")]
        print("| " + " | ".join(row) + " |")
        if r0["frames"] in NV:
            w = st.median(r["wall_s"] for r in g)
            k = st.median(core)
            nv = NV[r0["frames"]]
            dist.append(f"- {name} {arm}: clip {w:.2f} s, text encode + denoise + VAE decode {k:.2f} s; NVIDIA {nv[0]}: {k / nv[1]:.2f}x their time, {k - nv[1]:+.2f} s")
    x = later[a] / later[b]
    dist.append(
        f"- {name} {b} against {a}: later steps {later[a]:.0f} -> {later[b]:.0f} ms, {x:.2f}x (line: 1.55x = {later[a] / 1.55:.0f} ms; "
        f"{max(0.0, later[b] - later[a] / 1.55):.0f} ms per step still to cut)"
    )
print("\nReconciliation per cell (stage differences against the clip difference):")
print("\n".join(checks) or "- none")
if bad:
    print("\nCells not reported:")
    print("\n".join(bad))
print("\nDistance to the two acceptance lines:")
print("\n".join(dist) or "- none")
