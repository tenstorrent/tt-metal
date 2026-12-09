"""Task 1560: the byte table of chain1560.sh -> <root>/BYTES-1560.txt. The landing head's 15 s text ON clips (scene mo,
seeds 44, 42, 43; label flashon-t1560) against the clips task 1526 measured: flashon-ron (head f56c19aae289, job 255)
and flashon-mo (the tested head 4c8f8bd1563f, job 196). post1526.py's own compare: frames sha256, audio sha256 and the
bucket all there and equal, else DIFF with the reason; each row carries both clips' seconds.
  fasth3-cpu python bytes1560.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "t1526"))
import post1526 as P  # noqa: E402

P.PAIRS = [
    ("mos-n362-f6-t-s%d" % s, "flashon-t1560", ref, "15 s text ON seed %d: landing head against %s" % (s, what))
    for ref, what in (("flashon-ron", "the measured head f56c19aae289"), ("flashon-mo", "the tested head 4c8f8bd1563f"))
    for s in (44, 42, 43)
]
_write = P.write


def write(name, lines):
    lines[0] = "BYTES-1560 (task 1560): sha256 of frames and audio, and the bucket (padded length); left | right as named"
    _write("BYTES-1560.txt", lines)


P.write = write
if __name__ == "__main__":
    sys.exit(P.bytes_step())
