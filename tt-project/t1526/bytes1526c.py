"""Task 1526: the byte table of chain1526c.sh -> <root>/BYTES-c.txt. The cell rebased onto ltx-rt's new tip (R)
against the clips of the tested head 4c8f8bd1563f (chain1526.sh, chain1526b.sh), and at the one cell whose bytes the
new base changed (15 s first + last) against the new base. post1526.py's own compare: frames sha256, audio sha256 and
the bucket all there and equal, else DIFF with the reason; each row carries both clips' seconds.
  fasth3-cpu python bytes1526c.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import post1526 as P  # noqa: E402

T = "rebased head against the tested head"
P.PAIRS = (
    [("mos-n362-f6-t-s%d" % s, "flashon-ron", "flashon-mo", "15 s text ON seed %d: %s" % (s, T)) for s in (44, 42, 43)]
    + [
        ("mos-n362-f6-t-s%d" % s, "flashoff-roff", "flashoff-mo", "15 s text OFF seed %d: %s" % (s, T))
        for s in (44, 42, 43)
    ]
    + [
        ("ex4s-n362-f6-a-s44", "flashon-r15", "flashon-u15", "15 s first keyframe: " + T),
        ("ex4s-n362-f6-e-s44", "flashon-r15", "flashon-rb15", "15 s first + last: rebased head against its base"),
        ("ex4s-n243-f6-e-s44", "flashon-r10", "flashon-u10", "10 s first + last: " + T),
        ("mos-n243-f6-t-s44", "flashon-r10", "flashon-u10", "10 s text: " + T),
        ("mos-n124-f6-t-s44", "flashon-r5", "flashon-u5", "5 s text: " + T),
    ]
)
_write = P.write


def write(name, lines):
    lines[0] = "BYTES-C (task 1526): sha256 of frames and audio, and the bucket (padded length); left | right as named"
    _write("BYTES-c.txt", lines)


P.write = write
if __name__ == "__main__":
    sys.exit(P.bytes_step())
