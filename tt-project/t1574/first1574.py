"""Task 1574's FIRST line: seconds a call of 2b against 2a (text) and of 2e against 2d (first keyframe), seed 44.

Reads the per-clip records of arms b (as served) and ld (the driver's rungs, floor off); prints one line.
  T1526_ROOT=/home/smarton/fasth3/data/t1526 python first1574.py
"""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(os.environ.get("T1526_ROOT", "/home/smarton/fasth3/data/t1526"))


def clip(label, token):
    return json.loads((ROOT / "out" / label / ("%s-%s.json" % (label, token))).read_text())


def pair(name, token):
    a, b = clip("flashon-b1574", token), clip("flashld-t1574", token)
    same = a["noise_sha256"] == b["noise_sha256"]
    return "%s %.2f s a call at %s against %.2f s at %s as served (%+.2f s, %s noise)" % (
        name, b["call_s"], b["bucket"], a["call_s"], a["bucket"], b["call_s"] - a["call_s"], "same" if same else "OTHER")


if __name__ == "__main__":
    try:
        print("seed 44, one clip each, blx04: 2b " + pair("text", "mos-n243-f6-t-s44")
              + "; 2e " + pair("first keyframe", "ex4s-n243-f6-a-s44"))
    except (OSError, KeyError, ValueError) as e:
        sys.exit("first1574: %s" % e)
