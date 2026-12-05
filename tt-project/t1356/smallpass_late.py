"""smallpass_late.py: do the hold's late rows (fur detail and brightness at frame 120) already differ in the small
pass's own clips? Task 1356, CPU only, clips on disk: the one-pass 896x512 clips of arm H (sh, first-latent hold)
against arm N (sn, as served but for 0.1 % of keyframe noise; head D equal to the control's), seeds 42..51, same noise.
The chat's perframe.py (python -I, read-only; it cover-crops the start picture to the clip's size and takes BOX in
1344x768 units), BOX=100,330,320,240 for the fur rows, MARGIN=16. Not a row of RULE-INPUT.txt: a read for the proposal.

Run: harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1356/smallpass_late.py"""
import hashlib
import os
import sys

import re
import subprocess

X = "/home/smarton/fasth3/private/head-dip-rate/input"
PIC = "/home/smarton/fasth3/data/t1356/frames/ex4-first.png"
PERFRAME = "/home/smarton/chat-run/perframe.py"
BOX = "100,330,320,240"
FR = (8, 24, 120)
SEEDS = range(42, 52)
CLIPS = X + "/clips"
OUT = X + "/rows/smallpass-late.txt"


def num(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def perframe(clips, box):
    """step4h.py's call and parse (that script runs its main at import, so they are copied)."""
    env = dict(os.environ, MARGIN="16")
    env.pop("BOX", None)
    if box:
        env["BOX"] = BOX
    p = subprocess.run([sys.executable, "-I", PERFRAME, PIC] + clips, capture_output=True, text=True, env=env)
    if p.returncode:
        raise SystemExit(f"perframe rc {p.returncode}: {p.stderr[-300:]}")
    res, cur = {}, None
    for ln in p.stdout.splitlines():
        m = re.match(r"(\S+\.mp4) frames (\d+) still (\S+)% flicker (\S+)", ln)
        if m:
            cur = res.setdefault(m.group(1), {})
            continue
        m = re.match(r"\s*(frame|detail|luma)\s*:\s*(.*)", ln)
        if m and cur is not None:
            cur[m.group(1)] = [num(v) for v in m.group(2).split()]
    for v in res.values():
        idx = {int(f): i for i, f in enumerate(v.pop("frame", []))}
        for k in ("detail", "luma"):
            row = v.get(k, [])
            v[k] = {f: row[idx[f]] for f in FR if f in idx and idx[f] < len(row)}
    return res


def name(arm, seed):
    return f"v1t-ex4s-10-f8-{arm}-s{seed}"


def main():
    sha = hashlib.sha256(open(PERFRAME, "rb").read()).hexdigest()
    clip = {(a, s): f"{CLIPS}/{name(a, s)}.mp4" for a in ("sh", "sn") for s in SEEDS}
    L = ["smallpass-late: one pass of 8 Euler forwards at 896x512, hold (sh) against switch N (sn), seeds 42..51",
         f"perframe.py sha256 {sha} (python -I, BOX={BOX} for the fur rows, MARGIN=16)"]
    for label, box, key, fmt in (("fur detail", True, "detail", "{:.2f}"), ("brightness", False, "luma", "{:+.1f}")):
        pf = perframe(list(clip.values()), box)
        for f in FR:
            v = {a: [pf[os.path.basename(clip[(a, s)])][key][f] for s in SEEDS] for a in ("sh", "sn")}
            d = [h - n for h, n in zip(v["sh"], v["sn"])]
            L.append(f"{label} f{f}: sh mean {fmt.format(sum(v['sh']) / 10)} | sn mean {fmt.format(sum(v['sn']) / 10)}"
                     f" | sh - sn mean {sum(d) / 10:+.2f}, lower on {sum(x < 0 for x in d)} of 10 seeds; per seed sh - sn "
                     + " ".join(f"{x:+.2f}" for x in d))
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
