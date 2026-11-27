#!/usr/bin/env python3
"""t793 scoreboard: one markdown table from the results.jsonl files of this task's arms and of #772's 6 s arms.

  python3 tt-project/t793/table793.py            # prints the table and the distance lines
Rows of this task carry exact stage lines (test_t793_drive.py). Rows taken from #772 (run772.sh, 6 s clips already
measured there, not run again) carry what its driver logged: wall, time to the end of step 1, later steps and the
time after the last step. Figures are the mean of the timed reps after the first one (the first traced gen still
warms the decode path); the first rep is in the "first rep" column.
"""
import glob
import json
import os
import re
import statistics as st
import subprocess

R793 = "/home/smarton/fasth3/data/t793/out"
R772 = "/home/smarton/fasth3/data/t772/out"
D = os.path.dirname(os.path.abspath(__file__))
NV = {243: ("3.73 s (8 B300)", 3.73), 124: ("1.65 s (8 B300), 1.43 s (8 GB200)", 1.65)}
SECS = {243: "10 s", 158: "6 s", 124: "5 s"}


def jobs(results, key):
    out = []
    for path in results:
        if os.path.exists(path):
            for line in open(path):
                m = re.match(r"(\S+)\.\d+ job=(\d+) status=(\S+)", line)
                if m and m.group(1) == key and m.group(3) == "completed":
                    out.append(m.group(2))
    return ",".join(out) or "?"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


# jobs of the gens written before the driver logged its job id (from each arm's run.log)
OLD_JOBS = {("eros4", 243, "t2v", "dense"): "730", ("eros4", 243, "t2v", "sol"): "736"}


def warm(recs):
    """Timed gens after the first one of each process (a cold record opens a process)."""
    use, first, skip = [], [], False
    for r in recs:
        if r["kind"] == "cold":
            skip = True
        elif skip:
            first.append(r)
            skip = False
        else:
            use.append(r)
    return first, use or first


rows = []
for path in sorted(glob.glob(f"{R793}/*/*/results.jsonl")):
    first, use = warm(load(path))
    if not use:
        continue
    r0 = use[0]
    k4 = (r0["model"], r0["frames"], r0["task"], r0["arm"])
    job = ",".join(sorted({r.get("job") or OLD_JOBS.get(k4, "?") for r in use}))
    rows.append(
        dict(
            model=r0["model"], frames=r0["frames"], task=r0["task"], arm=r0["arm"], fwd=r0["steps"] - 1, n=len(use),
            first=mean(r["wall_s"] for r in first), wall=mean(r["wall_s"] for r in use), walls=[r["wall_s"] for r in use],
            best=min(r["wall_s"] for r in use),
            enc=mean(r["encoder_s"] for r in use), venc=mean(r["vae_encode_s"] for r in use),
            pre=mean(r["preamble_s"] for r in use), s1=mean(r["step1_s"] for r in use),
            steady=mean(x for r in use for x in r["step_ms"]), tail=mean(r["denoise_tail_s"] for r in use),
            den=mean(r["denoising_s"] for r in use), vae=mean(r["vae_s"] for r in use), vaes=[r["vae_s"] for r in use],
            aud=mean(r["audio_s"] for r in use),
            other=mean(r["other_s"] for r in use), job=job, src="#793",
            misses=sum(sum(r.get("cache_misses", {}).values()) for r in use),
        )
    )
for model in ("eros4", "lightx2v", "base"):
    for arm in ("dense", "d1", "hf1"):
        path = f"{R772}/{model}_f158/{arm}/results.jsonl"
        if not os.path.exists(path):
            continue
        for task in ("t2v", "fl2v"):
            recs = [r for r in load(path) if r["kind"] == "timed" and r["task"] == task]
            if not recs:
                continue
            use = recs[1:] or recs
            rows.append(
                dict(
                    model=model, frames=158, task=task, arm={"d1": "sol"}.get(arm, arm), fwd=recs[0]["steps"] - 1, n=len(use),
                    first=recs[0]["wall_s"], wall=mean(r["wall_s"] for r in use), walls=[r["wall_s"] for r in use],
                    to1=mean(r["to_step1_s"] for r in use), steady=mean(x for r in use for x in r["step_ms"]),
                    after=mean(r["after_denoise_s"] for r in use),
                    job=jobs([f"{os.path.dirname(D)}/t772/s1.results"], f"{model}-{arm}-f158"), src="#772",
                )
            )

order = {"eros4": 0, "lightx2v": 1, "base": 2}
rows.sort(key=lambda r: (order.get(r["model"], 9), -r["frames"], r["task"], r["arm"] != "dense", r["arm"]))
print("| model | clip | request | arm | forwards | gen wall s (reps) | first rep s | text encode | first-frame VAE encode | preamble | first step | later steps ms | denoise tail | VAE decode | audio decode | other | job | node | from |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
by = {(r["model"], r["frames"], r["task"], r["arm"]): r for r in rows}
REC = os.environ.get("FASTH3_RECONCILE") or os.path.join(os.path.dirname(D), "harness", "bin", "fasth3-reconcile")
STAGES = {"text encode": "enc", "first-frame VAE encode": "venc", "preamble": "pre", "first step": "s1", "denoise tail": "tail", "VAE decode": "vae", "audio decode": "aud", "other": "other"}


def gap(d, r):
    """The line printed instead of a row whose later-step saving does not explain its wall change against dense
    (harness charter note #799): it names the stage that holds the gap."""

    if not (d.get("steady") and r.get("steady") and d.get("wall") and r.get("wall") and os.path.exists(REC)):
        return None

    def stages(x):
        s = {name: x[k] for name, k in STAGES.items() if x[k] is not None}
        n = round((x["wall"] - sum(s.values())) / (x["steady"] / 1000))  # later steps, from the row's own stages
        s.update({"clip": x["wall"], "later steps": x["steady"] / 1000 * n})
        return s

    b, a = stages(d), stages(r)
    keep = [k for k in b if k in a]
    b, a = {k: b[k] for k in keep}, {k: a[k] for k in keep}
    q = json.dumps({"base": b, "arm": a, "changed": ["later steps"]})
    return subprocess.run([REC], input=q, capture_output=True, text=True).stdout.strip() or None


for r in rows:
    clip = f"{SECS.get(r['frames'], '?')} ({r['frames']} f)"
    walls = ", ".join(f"{w:.2f}" for w in r["walls"])
    d = by.get((r["model"], r["frames"], r["task"], "dense"))
    g = gap(d, r) if d and r["arm"] != "dense" and r["src"] == d["src"] == "#793" else None
    if g:
        print(f"| {r['model']} | {clip} | {r['task']} | {r['arm']} | {r['fwd']} | {g} |" + " |" * 13)
        continue
    if r["src"] == "#793":
        cells = [f(r["enc"]), f(r["venc"]), f(r["pre"]), f(r["s1"]), f(r["steady"], 0), f(r["tail"]), f(r["vae"]) + " (" + ", ".join(f"{v:.2f}" for v in r["vaes"]) + ")", f(r["aud"]), f(r["other"])]
    else:
        cells = [f"to end of step 1: {f(r['to1'])}", "", "", "", f(r["steady"], 0), f"after the last step: {f(r['after'])}", "", "", ""]
    print(f"| {r['model']} | {clip} | {r['task']} | {r['arm']} | {r['fwd']} | {f(r['wall'])} ({walls}) | {f(r['first'])} | " + " | ".join(cells) + f" | {r['job']} | blx04 | {r['src']} |")

print()
for (model, frames, task, arm), r in by.items():
    if arm == "dense":
        continue
    d = by.get((model, frames, task, "dense"))
    if d and d["steady"] and r["steady"]:
        x = d["steady"] / r["steady"]
        print(f"- {model} {SECS.get(frames)} {task} {arm}: later steps {d['steady']:.0f} -> {r['steady']:.0f} ms, {x:.2f}x over dense (line: 1.55x = {d['steady'] / 1.55:.0f} ms; {max(0.0, r['steady'] - d['steady'] / 1.55):.0f} ms per step still to cut)")
for (model, frames, task, arm), r in by.items():
    if frames in NV and model == "eros4" and r["src"] == "#793":
        core = None if r["enc"] is None else r["enc"] + r["den"] + r["vae"]
        print(f"- {model} {SECS[frames]} {task} {arm}: gen wall {r['wall']:.2f} s; text encode + denoise + VAE decode {f(core)} s; NVIDIA {NV[frames][0]}: {r['wall'] / NV[frames][1]:.2f}x their time, {r['wall'] - NV[frames][1]:+.2f} s; program-cache misses in timed reps: {r['misses']}")
