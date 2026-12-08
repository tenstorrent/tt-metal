"""Task 1526, run 5857: derive chain1526c.sh (the cell rebased onto ltx-rt's new tip, against the tested head) from
chain1526b.sh, and write bytes1526c.py, its byte table. Writes *.tmp beside the files; the caller renames them over."""
import pathlib
import sys

d = pathlib.Path(sys.argv[1])
s = (d / "chain1526b.sh").read_text()
hdr = """#!/bin/bash
# chain1526c.sh <rebased head R> <its base B2>
# ltx-rt moved under the cell while chain1526.sh ran (a62d02ddad61 -> c7a9095bf2e8: Flash builds no device time
# embedder, the 15 s first + last rung takes its own SDPA chunk pair). The cell's patch is the same after the rebase;
# this chain shows on the device that the rebased head renders what the tested head 4c8f8bd1563f rendered:
#    1 ron   R  flashon-ron    15 s text mo, served keys, warm clip + seeds 44, 42, 43 (bytes against job 196's clips)
#    2 roff  R  flashoff-roff  the same with MINIMAX_H3_AGMM_TABLE_FLOOR=0 (bytes against job 187's clips)
#    3 r15   R  flashon-r15    seed 44: 15 s first keyframe (against job 229's), 15 s first + last (against rb15's)
#    4 rb15  B2 flashon-rb15   seed 44: 15 s first + last at the new base (the cell whose bytes the new base changed)
#    5 r10   R  flashon-r10    seed 44: 10 s first + last and 10 s text (against job 231's)
#    6 r5    R  flashon-r5     seed 44: 5 s text alone in its process (against chain1526b.sh's u5)
#    BYTES bytes1526c.py -> /home/smarton/fasth3/data/t1526/BYTES-c.txt
# Same loop as chain1526.sh (chain_job, state file t1526/chain1526c.state, 600 s preemptable jobs, one in the line at
# a time). It writes RESULT-c.txt, last line `CHAIN1526C DONE`.
#   ttp detach chain1526c --idle-ok "waits on the blx04 broker" -- bash tt-project/t1526/chain1526c.sh <R> <B2>
"""
s = hdr + s[s.index("set -o pipefail") :]


def rep(old, new, count=None):
    global s
    assert old in s, old
    assert count is None or s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


rep("N=chain1526b;", "N=chain1526c;", 1)
rep('grep -q "chain1526b.sh "', 'grep -q "chain1526c.sh "')
rep('echo "chain1526b: no', 'echo "chain1526c: no')
rep('GAIN="GAIN PASS (chain1526.sh)";', 'GAIN="GAIN PASS (chain1526.sh)";')
a = s.index("arms 3<<EOF")
b = s.index("# BYTES: model-free, all six rows again.")
table = (
    "arms 3<<EOF\n"
    "ron $HEAD flashon-ron $MO Flash 15 s text mo at the rebased head, served keys (bucket 109568)\n"
    "roff $HEAD flashoff-roff $MO Flash 15 s text mo at the rebased head, floor off (bucket 111616)\n"
    "r15 $HEAD flashon-r15 $U15 Flash 15 s first keyframe and first + last at the rebased head, seed 44\n"
    "rb15 $BASE flashon-rb15 ex4s-n362-f6-e-s44 Flash 15 s first + last at the new base, seed 44\n"
    "r10 $HEAD flashon-r10 ex4s-n243-f6-e-s44,mos-n243-f6-t-s44 Flash 10 s first + last and 10 s text at the rebased head, seed 44\n"
    "r5 $HEAD flashon-r5 $U5 Flash 5 s text at the rebased head, seed 44, alone in its process\n"
    "EOF\n"
)
s = s[:a] + table + s[b:]
rep("# BYTES: model-free, all six rows again.", "# BYTES: model-free, the rebased head against the tested head.")
rep(
    "  rm -f $R/BYTES.txt\n  cpu $D/post1526.py bytes || true\n",
    "  rm -f $R/BYTES-c.txt\n  cpu $D/bytes1526c.py || true\n",
)
rep("grep '^BYTES TOTAL' $R/BYTES.txt", "grep '^BYTES TOTAL' $R/BYTES-c.txt")
a = s.index("T=$R/RESULT-b.txt.tmp")
tail = """T=$R/RESULT-c.txt.tmp
{ echo "CHAIN1526C (rebased head $HEAD, its base $BASE): the rebased cell against the tested head 4c8f8bd1563f"
  echo "jobs (id, status, exit):"; cat $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)"
  if [ -e $R/BYTES-c.txt ]; then cat $R/BYTES-c.txt; else echo "BYTES-C: not run"; fi
  [ ! -e $D/$N.safety_stop ] || { echo "safety stop:"; cat $D/$N.safety_stop; }
  echo "CHAIN1526C DONE"; } > $T
mv $T $R/RESULT-c.txt
ENDED=1
say "chain done fail=$FAIL:$SUMMARY"
"""
s = s[:a] + tail
assert "chain1526b" not in s.split("set -o pipefail", 1)[1].replace("chain1526b.sh's", ""), "a chain1526b name is left"
(d / "chain1526c.sh.tmp").write_text(s)

py = '''"""Task 1526: the byte table of chain1526c.sh -> <root>/BYTES-c.txt. The cell rebased onto ltx-rt's new tip (R)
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
'''
(d / "bytes1526c.py.tmp").write_text(py)
