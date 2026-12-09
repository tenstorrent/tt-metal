#!/usr/bin/env python3
"""vb1573.py: task 1573's VBench list and table (CPU only; the scoring itself is fasth3-score's).

  vb1573.py list <list file>   writes the list for `tt-project/harness/bin/fasth3-score --list <list file>`: one line
                               a timed clip (4 arms x seeds 44, 42, 43 = 12), `<clip.mp4> <tag> <dims> <log file>`.
                               The clips are qual1573.sh's raw exports (<pairs>/m/clips/<label>-<token>-raw.mp4).
                               Exit 1 when a clip is missing (the list holds the ones that are there).
  vb1573.py table              three-seed means per arm and dimension against 1a, from the `VB {...}` line of each
                               log. The rule: an arm's mean not below 1a's; a miss within the spread |1a - 1d| is
                               tolerated. No log at all: prints "VBench pending".
Root: T1526_ROOT; pairs folder: QUAL_PAIRS (default <root>/out/pairs-1573); logs: <pairs>/vb/.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("T1526_ROOT", "/home/smarton/fasth3/data/t1526"))
PAIRS = Path(os.environ.get("QUAL_PAIRS", str(ROOT / "out" / "pairs-1573")))
TOKEN = os.environ.get("T1573_TOKEN", "ex4s-n362-f6-a")
SEEDS = [int(s) for s in os.environ.get("T1573_SEEDS", "44,42,43").split(",")]
ARMS = [
    tuple(a.split(":"))[:2]
    for a in os.environ.get(
        "T1573_ARMS", "1a:flashoff-f1a:111616,1b:flashld-f1b:111360,1c:flashon-f1c:111360,1d:flashld-f1d:111872"
    ).split(",")
]
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")


def name(label, seed):
    return "%s-%s-s%d" % (label, TOKEN, seed)


def log_of(label, seed):
    return PAIRS / "vb" / (name(label, seed) + ".log")


def make_list(path):
    (PAIRS / "vb").mkdir(parents=True, exist_ok=True)
    lines, missing = [], []
    for _key, label in ARMS:
        for seed in SEEDS:
            clip = PAIRS / "m" / "clips" / (name(label, seed) + "-raw.mp4")
            if not clip.exists():
                missing.append(str(clip))
                continue
            lines.append("%s vb1573-%s %s %s" % (clip, name(label, seed), ",".join(DIMS), log_of(label, seed)))
    Path(path).write_text("".join(x + "\n" for x in lines))
    print("vb1573 list: %d of %d clips in %s" % (len(lines), len(ARMS) * len(SEEDS), path))
    for m in missing:
        print("vb1573 list: no clip %s" % m)
    return 1 if missing else 0


def score(label, seed):
    try:
        rows = [x for x in log_of(label, seed).read_text(errors="replace").splitlines() if x.startswith("VB {")]
        return json.loads(rows[-1][3:]) if rows else None
    except OSError:
        return None


def table():
    got = {(k, s): score(label, s) for k, label in ARMS for s in SEEDS}
    have = sum(v is not None for v in got.values())
    if not have:
        print("VBench pending: no scored clip yet under %s (fasth3-score took no row)" % (PAIRS / "vb"))
        return 0
    print("VBENCH-1573 (%s): %d of %d clips scored; three-seed means, an arm against 1a (the rule: not below 1a's)" % (TOKEN, have, len(got)))
    print("| dimension | arm | " + " | ".join("s%d" % s for s in SEEDS) + " | mean | against 1a | spread |1a - 1d| | verdict |")
    print("|---|---|" + "---|" * (len(SEEDS) + 4))
    base_key = ARMS[0][0]
    for dim in DIMS:
        mean = {}
        for k, _label in ARMS:
            v = [(got[(k, s)] or {}).get(dim) for s in SEEDS]
            mean[k] = sum(v) / len(v) if all(x is not None for x in v) else None
        spread = abs(mean[base_key] - mean["1d"]) if mean.get(base_key) is not None and mean.get("1d") is not None else None
        for k, _label in ARMS:
            v = [(got[(k, s)] or {}).get(dim) for s in SEEDS]
            cells = " | ".join("pending" if x is None else "%.4f" % x for x in v)
            if mean[k] is None or mean[base_key] is None:
                verdict, diff = "pending (not all three seeds scored)", "-"
            elif k == base_key:
                verdict, diff = "the base", "-"
            else:
                d = mean[k] - mean[base_key]
                diff = "%+.4f" % d
                if k == "1d":
                    verdict = "the spread arm: decides nothing"
                elif d >= -1e-9:
                    verdict = "PASS"
                elif spread is None:
                    verdict = "MISS"
                elif -d <= spread + 1e-9:
                    verdict = "MISS, TOLERATED (within the spread)"
                elif -d <= 3 * spread + 1e-9:
                    verdict = "MISS within 3 times the spread"
                else:
                    verdict = "MISS beyond 3 times the spread"
            print("| %s | %s | %s | %s | %s | %s | %s |" % (
                dim, k, cells, "pending" if mean[k] is None else "%.4f" % mean[k], diff,
                "n/a" if spread is None else "%.4f" % spread, verdict))
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "list":
        sys.exit(make_list(sys.argv[2]))
    if sys.argv[1:] == ["table"]:
        sys.exit(table())
    sys.exit(__doc__.strip())
