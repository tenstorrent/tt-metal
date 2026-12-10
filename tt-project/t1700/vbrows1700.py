#!/usr/bin/env python3
"""VBench rows of the four arms of task 1700, from the `VB {json}` lines fasth3-score wrote (text only).

  vbrows1700.py [<out file>]     default /home/smarton/fasth3/private/flash-look-1210/rows/VBENCH.txt

Per arm and seed: the five dimensions, the difference against stock (arm A) of the same seed, and the rule's VBench
line (written before the renders): a seed misses when imaging quality is more than 0.004 lower or motion smoothness
more than 0.001 lower than stock's. A row whose log has no VB line yet reads `-` and the verdict says so.
"""
import json
import sys
from pathlib import Path

VB = Path("/home/smarton/fasth3/data/t1700/post/vb")
OLD = Path("/home/smarton/fasth3/data/t1686/post/vb")  # task 1686 scored the same stock clips (byte for byte)
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/private/flash-look-1210/rows/VBENCH.txt")
SEEDS = (44, 42, 43)
ARMS = [
    ("A", "fl1700a-stock", "stock"),
    ("B", "fl1700b-lr23", "first forward at two-thirds size"),
    ("C", "fl1700a-lofi-56", "LoFi on forwards 5 and 6"),
    ("D", "fl1700b-lr23-lofi-56", "both"),
]
DIMS = [  # name in the VB line, column title, allowance below stock (None: reported only)
    ("imaging_quality", "imaging quality", 0.004),
    ("motion_smoothness", "motion smoothness", 0.001),
    ("subject_consistency", "subject consist.", None),
    ("background_consistency", "background consist.", None),
    ("dynamic_degree", "dynamic degree", None),
]


def scores(folder, label, seed):
    out = {}
    for part in ("fast", "ms", "dd"):
        p = folder / f"{label}-s{seed}-{part}.log"
        if not p.exists():
            continue
        for ln in p.read_text(errors="replace").splitlines():
            if ln.startswith("VB "):
                out.update({k: v for k, v in json.loads(ln[3:]).items() if k != "tag"})
    return out


def cell(v, sign=False):
    return "-" if v is None else (f"{v:+.4f}" if sign else f"{v:.4f}")


def main():
    got = {(a, s): scores(VB, lab, s) for a, lab, _ in ARMS for s in SEEDS}
    lines = [
        "VBench rows: Flash 10 s text 1344x768, four arms, seeds 44, 42 and 43 (FastH3 task 1700, tree d9649bb06011)",
        "",
        "Scored through fasth3-score on the Beanfield CPU host yyz2-c31u02, on the clips the picture jobs exported",
        "(the `-raw.mp4` copy of each clip, as in task 1686). Higher is better in every column.",
        "VBench line of the rule (written before the renders): a seed misses when imaging quality is more than 0.004",
        "lower, or motion smoothness more than 0.001 lower, than stock's of the same seed. The other columns are",
        "reported with no allowance. B and D are other scenes than stock from the same noise, so their differences",
        "also carry the change of scene.",
        "",
        f"{'arm':4} {'seed':5} " + " ".join(f"{t:>20}" for _, t, _ in DIMS),
    ]
    for a, _, what in ARMS:
        for s in SEEDS:
            lines.append(f"{a:4} {s:<5} " + " ".join(f"{cell(got[a, s].get(d)):>20}" for d, _, _ in DIMS))
        vals = [[got[a, s].get(d) for s in SEEDS] for d, _, _ in DIMS]
        means = [sum(v) / len(v) if all(x is not None for x in v) else None for v in vals]
        lines.append(f"{a:4} {'mean':5} " + " ".join(f"{cell(m):>20}" for m in means))
    lines += ["", "Against stock, same seed (arm - stock; below 0 = arm lower):"]
    lines.append(f"{'arm':4} {'seed':5} " + " ".join(f"{t:>20}" for _, t, _ in DIMS) + "   VBench line")
    verdicts = {}
    for a, _, what in ARMS[1:]:
        res = []
        for s in SEEDS:
            ds, why = [], []
            for d, t, tol in DIMS:
                x, y = got[a, s].get(d), got["A", s].get(d)
                ds.append(None if x is None or y is None else x - y)
                if tol is not None:
                    if ds[-1] is None:
                        why.append(f"{t} not scored")
                    elif ds[-1] < -tol:
                        why.append(f"{t} {ds[-1]:+.5f} (allowance -{tol})")
            v = (
                "not scored yet"
                if any("not scored" in w for w in why)
                else ("MISS: " + "; ".join(why) if why else "holds")
            )
            res.append(v)
            lines.append(f"{a:4} {s:<5} " + " ".join(f"{cell(x, True):>20}" for x in ds) + f"   {v}")
        n = sum(1 for v in res if v == "holds")
        verdicts[a] = f"{what}: VBench line holds on {n} of 3 seeds" + (
            "" if n == 3 else " (" + ", ".join(f"seed {s} {v}" for s, v in zip(SEEDS, res) if v != "holds") + ")"
        )
    lines += [""] + [f"Arm {a}: {v}." for a, v in verdicts.items()]
    old = [(s, d, scores(OLD, "fl1686b-stock", s).get(d), got["A", s].get(d)) for s in SEEDS for d, _, _ in DIMS]
    both = [(s, d, x, y) for s, d, x, y in old if x is not None and y is not None]
    if both:
        worst = max(abs(x - y) for _, _, x, y in both)
        lines += [
            "",
            f"Check of the scoring: stock's clips are byte for byte task 1686's stock clips; over {len(both)} scores the "
            f"largest difference between this scoring and task 1686's is {worst:.4f}.",
        ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    done = sum(1 for k in got for d, _, _ in DIMS if got[k].get(d) is not None)
    print(f"VBENCH {OUT}: {done} of {len(got) * len(DIMS)} scores; " + "; ".join(verdicts.values()))


if __name__ == "__main__":
    main()
