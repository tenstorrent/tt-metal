"""Task 1574's bytes table: post1526's bytes step over this task's pairs (same clip token, two labels).

2c against 2b and 2f against 2e (the head's own rung against the driver's rung of the same length, floor off: the
programs are the same, so the bytes should be), then the UNCHANGED line of RULE-port-add-1574.txt: the other cells'
clips at H1 and at H2 against the base's, from processes with the same plan.
  T1526_ROOT=/home/smarton/fasth3/data/t1526 python bytes1574.py   -> $T1526_ROOT/BYTES-1574.txt
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "t1526"))
import post1526 as P  # noqa: E402

TX = ["mos-n243-f6-t-s%d" % s for s in (44, 42, 43)]
KF = ["ex4s-n243-f6-a-s%d" % s for s in (44, 42, 43)]
B, LD, H1, H2 = "flashon-b1574", "flashld-t1574", "flashon-h1574t", "flashon-h1574k"
P.PAIRS = (
    [(t, H1, LD, "2c against 2b: 10 s text, H1's rung against the driver's 73728") for t in TX]
    + [(t, H2, LD, "2f against 2e: 10 s first keyframe, H2's rung against the driver's 75776") for t in KF]
    + [(t, H1, B, "unchanged at H1: 10 s first keyframe") for t in KF]
    + [("ex4s-n243-f6-e-s44", H1, B, "unchanged at H1: 10 s first + last")]
    + [(t, H2, H1, "unchanged at H2: 10 s text against H1's") for t in TX]
    + [("ex4s-n243-f6-e-s44", H2, B, "unchanged at H2: 10 s first + last")]
    + [("mos-n124-f6-t-s44", "flashon-h11574s", "flashon-b1574s", "unchanged at H1: 5 s text")]
    + [("ex4s-n124-f6-a-s44", "flashon-h11574s", "flashon-b1574s", "unchanged at H1: 5 s first keyframe")]
    + [("mos-n124-f6-t-s44", "flashon-h21574s", "flashon-b1574s", "unchanged at H2: 5 s text")]
    + [("ex4s-n124-f6-a-s44", "flashon-h21574s", "flashon-b1574s", "unchanged at H2: 5 s first keyframe")]
)
_write = P.write


def write(name, lines):
    lines[0] = "BYTES-1574 (task 1574): sha256 of frames and audio, and the bucket (padded length); left | right as named"
    _write("BYTES-1574.txt", lines)


P.write = write
if __name__ == "__main__":
    sys.exit(P.bytes_step())
