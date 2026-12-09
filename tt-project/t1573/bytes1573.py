"""Task 1573: the rule's UNCHANGED check -> <root>/BYTES-1573.txt. NOT called by chain1573.sh: run it only for a head
whose arm gains and holds its lines (RULE-port-add-1573.txt), after one extra blx04 job has rendered the seed-44 clips
of the other six cells on that head under the label flashon-h1573 (README.md gives the job line).
Each head clip against kept clips of the base under <root>/out/ (post1526.py's own compare: frames sha256, audio
sha256 and the bucket all there and equal, else DIFF with the reason):
  15 s text           mos-n362-f6-t-s44    flashon-ron (job 255, bucket 109568)
  15 s first + last   ex4s-n362-f6-e-s44   flashon-r15 (job 261) and flashon-b15 (job 233)
  10 s first + last   ex4s-n243-f6-e-s44   flashon-r10 (job 264) and flashon-b10 (job 236)
  10 s text           mos-n243-f6-t-s44    flashon-r10 and flashon-b10
  5 s text            mos-n124-f6-t-s44    flashon-r5 (job 265) and flashon-b5 (job 252)
  10 s first keyframe ex4s-n243-f6-a-s44   no kept clip: flashon-p1573, a base job on the head's parent commit
The kept clips were rendered before later commits of ltx-rt; a DIFF against them is settled by the same clip from the
parent job (flashon-p1573), not by the kept clip.
  fasth3-cpu python -I bytes1573.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "t1526"))
import post1526 as P  # noqa: E402

HEAD = "flashon-h1573"
P.PAIRS = [
    (tok, HEAD, ref, "%s: the head against %s" % (what, ref))
    for tok, what, refs in (
        ("mos-n362-f6-t-s44", "15 s text", ("flashon-ron",)),
        ("ex4s-n362-f6-e-s44", "15 s first + last", ("flashon-r15", "flashon-b15")),
        ("ex4s-n243-f6-a-s44", "10 s first keyframe", ("flashon-p1573",)),
        ("ex4s-n243-f6-e-s44", "10 s first + last", ("flashon-r10", "flashon-b10")),
        ("mos-n243-f6-t-s44", "10 s text", ("flashon-r10", "flashon-b10")),
        ("mos-n124-f6-t-s44", "5 s text", ("flashon-r5", "flashon-b5")),
    )
    for ref in refs
]
_write = P.write


def write(name, lines):
    lines[0] = "BYTES-1573 (task 1573, UNCHANGED): sha256 of frames and audio, and the bucket (padded length); head | reference as named"
    _write("BYTES-1573.txt", lines)


P.write = write
if __name__ == "__main__":
    sys.exit(P.bytes_step())
