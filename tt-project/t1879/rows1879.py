#!/usr/bin/env python3
"""Task 1879: the VBench rows of the scored lists as markdown, read from the lists' log files (model-free).

  rows1879.py nvsched   rows per case, seed and dimension: arm, dense twin, arm minus dense, beside the
                        scorer's repeatability (max minus min of the scorings of the same bytes)
  rows1879.py voice     the Flash first + last voice arms beside their twins
  rows1879.py repeat    the repeat rows alone (the dense twin of arm A first + last, seed 42, scored three times;
                        the repeat of cell A-fl's 4-step twin was closed with the s7 line, order 5963)

A clip with no VB line yet prints `-`: queued is not scored. No average across cases or seeds.
"""
import json
import os
import re
import sys

D = os.environ.get("ROWS1879_DIR", "/home/smarton/fasth3/data/t1879/vb")
DIMS = ["subject_consistency", "background_consistency", "motion_smoothness", "imaging_quality"]
TF = "temporal_flickering"  # scored as a list of its own (nvsched-tf.list): a failure there cannot cost the other rows
CASES = [("A-fl", "nvsched-af.list", "d0", "d5"), ("B-fl", "nvsched-bf.list", "d0", "d3")]


def vb(log):
    """The last VB line of a log as a dict, or None."""
    row = None
    try:
        with open(log, errors="replace") as f:
            for line in f:
                if line.startswith("VB {"):
                    row = json.loads(line[3:])
    except (OSError, ValueError):
        return None
    return row


def logs(name):
    """{log file's base name without .log: path} of a list."""
    out = {}
    try:
        with open(os.path.join(D, name)) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 4:
                    out[os.path.basename(parts[-1])[:-4]] = parts[-1]
    except OSError:
        pass
    return out


def both(p, k):
    """The VB row of an nvsched clip with its temporal_flickering row (list nvsched-tf, same log name) merged in."""
    r = dict(vb(p) or {})
    r.update(vb(logs("nvsched-tf.list").get(k, "")) or {})
    r.pop("tag", None)
    return r or None


DEC = int(os.environ.get("ROWS1879_DEC", "4"))  # 6 where the repeatability is 0 and the sign of a difference counts


def num(v):
    return "-" if v is None else "%.*f" % (DEC, v)


def diff(a, b):
    return "-" if a is None or b is None else "%+.*f" % (DEC, a - b)


def spread(rows, dim):
    """(max minus min, count) of one dimension over the scorings of the same bytes."""
    vals = [r[dim] for r in rows if r and dim in r]
    return (max(vals) - min(vals), len(vals)) if len(vals) > 1 else (None, len(vals))


def repeats():
    """{label: [rows]} of the clips scored more than once."""
    af = logs("nvsched-af.list")
    base = [k for k in af if k.endswith("-s42-d5")]
    reps = [both(af[k], k) for k in sorted(af) if "-s42-d5" in k and (k in base or "-rep" in k)]
    return {"A-fl dense twin, seed 42 (task 1882)": reps}


def cmd_repeat():
    print("| clip scored again (same bytes) | dimension | scorings | values | max minus min |")
    print("|---|---|---|---|---|")
    for label, rows in repeats().items():
        for dim in DIMS + [TF, "dynamic_degree"]:
            vals = [r[dim] for r in rows if r and dim in r]
            if not vals:
                continue
            s, n = spread(rows, dim)
            print("| %s | %s | %d | %s | %s |" % (label, dim, n, " / ".join("%.6f" % v for v in vals),
                                                "-" if s is None else "%.6f" % s))


REP = "A-fl dense twin, seed 42 (task 1882)"
VOICE_ARMS = (("v6", "t6", "voice, 6 forwards"), ("v4", "t4", "voice, 4 forwards"),
              ("p6", "t6", "prompt-form arm, 6 forwards"))


def nvsched_rows(only=None):
    """[(case, seed, dimension, arm, dense)] of both cases, or of the one case named (A-fl or B-fl)."""
    out = []
    for case, name, arm, dense in CASES:
        if only and case != only:
            continue
        ls = logs(name)
        for seed in (42, 43, 44):
            a = d = None
            for k, p in ls.items():
                if "-rep" in k:
                    continue
                if k.endswith("-s%d-%s" % (seed, arm)):
                    a = both(p, k)
                elif k.endswith("-s%d-%s" % (seed, dense)):
                    d = both(p, k)
            for dim in DIMS + [TF]:
                out.append((case, seed, dim, (a or {}).get(dim), (d or {}).get(dim)))
    return out


def cmd_nvsched(only=None):
    reps = repeats()[REP]
    print("| case | seed | dimension | arm | dense twin | arm minus dense | scorer repeatability (same bytes, max minus min) |")
    print("|---|---|---|---|---|---|---|")
    for case, seed, dim, av, dv in nvsched_rows(only):
        s, n = spread(reps, dim)
        rep = "-" if s is None else "%.6f (%d scorings)" % (s, n)
        print("| %s | %d | %s | %s | %s | %s | %s |" % (case, seed, dim, num(av), num(dv), diff(av, dv), rep))


def voice_rows():
    """[(seed, what, twin, dimension, arm, twin's value)] of the Flash first + last voice clips."""
    ls = {}
    ls.update(logs("flash-voice.list"))
    ls.update(logs("flash-voice-s4344.list"))
    rows = {}
    for k, p in ls.items():
        m = re.search(r"([a-z]\d)(?:s\d+)?-s(\d+)$", k)
        if m:
            rows[(m.group(1), int(m.group(2)))] = vb(p)
    out = []
    for seed in (42, 43, 44):
        for arm, twin, what in VOICE_ARMS:
            if (arm, seed) not in rows:
                continue
            a, t = rows.get((arm, seed)), rows.get((twin, seed))
            for dim in DIMS:
                out.append((seed, what, twin, dim, (a or {}).get(dim), (t or {}).get(dim)))
    return out


def cmd_voice():
    print("| seed | arm | twin | dimension | arm | twin | arm minus twin |")
    print("|---|---|---|---|---|---|---|")
    for seed, what, twin, dim, av, tv in voice_rows():
        print("| %d | %s | %s | %s | %s | %s | %s |" % (seed, what, twin, dim, num(av), num(tv), diff(av, tv)))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    run = {"nvsched": cmd_nvsched, "voice": cmd_voice, "repeat": cmd_repeat}.get(what)
    if not run:
        sys.exit(__doc__)
    run(*sys.argv[2:3]) if what == "nvsched" else run()
