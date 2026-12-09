#!/usr/bin/env python3
"""lib1574.py: what task 1574's result readers share (time1574.py, qual1574.sh / qualtab1574.py, verdict1574.py).
The arms and cells of /home/smarton/fasth3/private/flash/RULE-port-add-1574.txt, read from files only (CPU light).

Environment (all optional; the defaults are the task's own):
  T1574_ROOT   where the device clips are: <root>/out/<label>/<label>-<token>.json  (/home/smarton/fasth3/data/t1526)
  T1574_OUT    where the result files, pairs1574/ and vb-1574.list go                 (the root)
  T1574_OFF, T1574_LD, T1574_H1, T1574_H2, T1574_S     the five labels
  T1574_OFF_K, T1574_LD_K, T1574_S_K                   the first-keyframe cell's OFF / ld / DENSE2 label, when a test
                                                       maps it to another label than the text cell's
  T1574_TOK_T, T1574_TOK_K   the cells' clip tokens without the seed (mos-n243-f6-t, ex4s-n243-f6-a)
  T1574_SEEDS                44,42,43
  T1574_BUCKETS              text:<off>,<ld>,<on>,<dense2>;first:<off>,<ld>,<on>,<dense2>
  T1574_BYTES                the bytes table verdict1574.py reads (<out>/BYTES-1574.txt, else <root>/BYTES-1574.txt)
`lib1574.py sh` prints these as shell assignments (qual1574.sh evals them).
"""
import json
import os
import shlex
import sys
from pathlib import Path

T = Path("/home/smarton/fasth3/tt-metal/tt-project")
RULE = "/home/smarton/fasth3/private/flash/RULE-port-add-1574.txt"


def env(name, default):
    return os.environ.get(name) or default


ROOT = Path(env("T1574_ROOT", "/home/smarton/fasth3/data/t1526"))
OUT = Path(env("T1574_OUT", str(ROOT)))
CLIPS = ROOT / "out"
PAIRS = OUT / "pairs1574"
WORK = PAIRS / "work"
VBLIST = OUT / "vb-1574.list"
VBDIR = OUT / "vb1574"
DIMS = ["subject_consistency", "background_consistency", "imaging_quality"]
SEEDS = [int(s) for s in env("T1574_SEEDS", "44,42,43").replace(",", " ").split()]
OFF = env("T1574_OFF", "flashon-b1574")
LD = env("T1574_LD", "flashld-t1574")
H1 = env("T1574_H1", "flashon-h1574t")
H2 = env("T1574_H2", "flashon-h1574k")
S = env("T1574_S", "flashld-s1574")
OFF_K, LD_K, S_K = env("T1574_OFF_K", OFF), env("T1574_LD_K", LD), env("T1574_S_K", S)
TOK_T, TOK_K = env("T1574_TOK_T", "mos-n243-f6-t"), env("T1574_TOK_K", "ex4s-n243-f6-a")
_B = {"text": [76800, 73728, 73728, 74752], "first": [76800, 75776, 75776, 76288]}
for _part in env("T1574_BUCKETS", "").split(";"):
    if ":" in _part:
        _B[_part.split(":")[0].strip()] = [int(x) for x in _part.split(":")[1].split(",")]

# cell -> its token, the rule's gain line (s), the author's table (s a call), the head that lands, and its arms:
# (the rule's name, key, label, the bucket its log must show). key: off, ld, on, s (DENSE2, the spread arm).
CELLS = {
    "text": dict(
        name="text", token=TOK_T, line=0.30, author=13.54, head="H1",
        arms=[("2a", "off", OFF, _B["text"][0]), ("2b", "ld", LD, _B["text"][1]), ("2c", "on", H1, _B["text"][2]),
              ("DENSE2", "s", S, _B["text"][3])],
        beside=[("H2 text", "h2", H2, _B["text"][2])],
    ),
    "first": dict(
        name="first keyframe", token=TOK_K, line=0.10, author=14.20, head="H2",
        arms=[("2d", "off", OFF_K, _B["first"][0]), ("2e", "ld", LD_K, _B["first"][1]),
              ("2f", "on", H2, _B["first"][2]), ("DENSE2", "s", S_K, _B["first"][3])],
        beside=[("H1 first", "h1", H1, _B["first"][0])],
    ),
}
WHAT = {"off": "OFF: the base as served", "ld": "the base, floor off, the driver's own rung", "on": "ON: the head",
        "s": "DENSE2: the spread arm", "h1": "beside: H1's first-keyframe clips (unchanged)",
        "h2": "beside: H2's text clips"}


def arm(cell, key):
    """(rule name, key, label, bucket) of one arm of a cell."""
    return next(a for a in CELLS[cell]["arms"] if a[1] == key)


def clip_name(label, token, seed, warm=False):
    return "%s-%s%s-s%d" % (label, "w" if warm else "", token, seed)


def load(label, name):
    """The clip's record, or None."""
    try:
        v = json.loads((CLIPS / label / (name + ".json")).read_text())
        return v[0] if isinstance(v, list) else v
    except (OSError, ValueError, IndexError):
        return None


def timed(label, token):
    """{seed: record} of the label's timed clips of this token (a warm clip, w*, is never one)."""
    out = {}
    for s in SEEDS:
        j = load(label, clip_name(label, token, s))
        if j is not None and not j.get("warm_up_clip"):
            out[s] = j
    return out


def warm(label, token):
    """[(clip name, record)] of the label's untimed clips of this token."""
    out = []
    for f in sorted((CLIPS / label).glob("%s-w%s-s*.json" % (label, token))):
        j = load(label, f.name[:-5])
        if j is not None:
            out.append((f.name[:-5], j))
    return out


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


if __name__ == "__main__":
    if sys.argv[1:] != ["sh"]:
        sys.exit(__doc__.strip())
    for k, v in (("ROOT", ROOT), ("OUTD", OUT), ("OFF", OFF), ("LD", LD), ("H1", H1), ("H2", H2), ("S", S),
                 ("OFFK", OFF_K), ("LDK", LD_K), ("SK", S_K), ("TT", TOK_T), ("TK", TOK_K),
                 ("SEEDS", " ".join(map(str, SEEDS))), ("VBL", VBLIST), ("VBD", VBDIR), ("DIMS", ",".join(DIMS))):
        print("%s=%s" % (k, shlex.quote(str(v))))
