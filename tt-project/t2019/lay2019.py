#!/usr/bin/env python3
"""Task 2019: where the clips are and which arm is read against which (the only layout knowledge of the reader kit).

out/<job>/<arm>/clip-<arm>-<scene>-s<seed>.mp4, ykeys-..., audio-..., rows.jsonl. Arm A of job j1 is the quality
reference of every arm (same noise); seconds are compared only inside one job (B against j1/A; C, C2 against j2/A).
T2019_DATA / T2019_LOOK move the data and look folders (the synthetic test)."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = Path(os.environ.get("T2019_DATA", "/home/smarton/fasth3/data/t2019"))
LOOK = Path(os.environ.get("T2019_LOOK", "/home/smarton/fasth3/private/t2019-hyperflow-matmul"))
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
REF, REF_JOB = "A", "j1"
JOB = {"A": "j1", "B": "j1", "C": "j2", "C2": "j2"}
SCENES = ("ex4", "home")
SEEDS = (42, 43, 44)
LABEL = {"A": "A as served", "B": "B ErosMax settings", "C": "C LoFi feed-forward", "C2": "C2 LoFi ff + balanced pins"}
SETTING = {
    "B": "LoFi attention (SDPA lofi; B against C2)",
    "C2": "balanced pins (C2 against C)",
    "C": "LoFi feed-forward (C against A)",
}


def job_of(arm):
    if arm in JOB:
        return JOB[arm]
    hit = sorted(p.parent.name for p in (D / "out").glob("j*/%s" % arm))
    if not hit:
        raise SystemExit("no out/j*/%s under %s" % (arm, D))
    return hit[0]


def f(kind, job, arm, scene, seed, ext):
    return D / "out" / job / arm / ("%s-%s-%s-s%d.%s" % (kind, arm, scene, seed, ext))


def tag(arm, scene, seed):
    return "%s-%s-s%d" % (arm, scene, seed)


def split(t):
    """tag -> (arm, scene, seed)."""
    head, seed = t.rsplit("-s", 1)
    arm, scene = head.split("-", 1)
    return arm, scene, int(seed)


def rows(job, arm):
    """(clip rows, load rows) of out/<job>/<arm>/rows.jsonl; a clip that ran again: its last row."""
    p = D / "out" / job / arm / "rows.jsonl"
    clips, loads = {}, []
    if p.exists():
        for line in open(p):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("row") == "load":
                loads.append(r)
            elif r.get("row", "clip") == "clip" and "seed" in r:
                clips[(r.get("scene"), r["seed"])] = r
    return list(clips.values()), loads


def read_dir(arm):
    p = D / "read" / arm
    p.mkdir(parents=True, exist_ok=True)
    return p


def pairs(arm):
    """Lines of read/<arm>/pairs-A-<arm>.tsv as lists (None for '-')."""
    out = []
    for line in open(read_dir(arm) / ("pairs-%s-%s.tsv" % (REF, arm))):
        if line.strip() and not line.startswith("#"):
            c = line.rstrip("\n").split("\t")
            out.append([None if v in ("-", "") else v for v in c + ["-"] * (7 - len(c))][:7])
    return out


def rate(arm):
    """Sampling rate of the sound tracks (rows.jsonl of arm A of job j1, else the arm's; 32000 if not written)."""
    for job, a in ((REF_JOB, REF), (job_of(arm), arm)):
        for r in rows(job, a)[0]:
            if r.get("sampling_rate"):
                return int(r["sampling_rate"])
    return 32000


if __name__ == "__main__":  # post2019.sh's helpers
    import sys

    if sys.argv[1] == "rate":
        print(rate(sys.argv[2]))
    elif sys.argv[1] == "done":  # exit 0 when every pair of the arm has a line in the jsonl file
        p = Path(sys.argv[3])
        have = {json.loads(l)["tag"] for l in open(p) if l.strip()} if p.exists() else set()
        sys.exit(0 if all(c[2] in have for c in pairs(sys.argv[2])) else 1)
    elif sys.argv[1] == "pairs":  # left <tab> right <tab> tag
        for c in pairs(sys.argv[2]):
            print("\t".join(c[:3]))
