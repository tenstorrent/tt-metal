"""Task 1574's bytes table of the second chain (chain1574b.sh, arms at ltx-rt's tip ba296b215de6 and the two heads).

The UNCHANGED line of RULE-port-add-1574.txt: the other cells' clips at H1 and at H2 against the tip's, from processes
with the same plan. 2c against 2b and 2f against 2e are not here: 2b and 2e were made before the tip's decode change.
  T1526_ROOT=/home/smarton/fasth3/data/t1526 python bytes1574b.py   -> $T1526_ROOT/BYTES-1574b.txt
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "t1526"))
import post1526 as P  # noqa: E402

TX = ["mos-n243-f6-t-s%d" % s for s in (44, 42, 43)]
KF = ["ex4s-n243-f6-a-s%d" % s for s in (44, 42, 43)]
U = "ex4s-n243-f6-e-s44"
B, H1, H2 = "flashon-b21574", "flashon-x1574t", "flashon-x1574k"
P.PAIRS = (
    [(t, H1, B, "unchanged at H1: 10 s first keyframe") for t in KF]
    + [(U, H1, B, "unchanged at H1: 10 s first + last")]
    + [(t, H2, H1, "unchanged at H2: 10 s text against H1's") for t in TX]
    + [(U, H2, B, "unchanged at H2: 10 s first + last")]
)
_write = P.write


def write(name, lines):
    lines[0] = "BYTES-1574b (task 1574): sha256 of frames and audio, and the bucket (padded length); left | right as named"
    _write("BYTES-1574b.txt", lines)


P.write = write
if __name__ == "__main__":
    sys.exit(P.bytes_step())
