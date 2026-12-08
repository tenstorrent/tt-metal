"""Task 1526, run 5857: derive chain1526b.sh (the 5 s text pair alone) from chain1526.sh and point the 5 s row of
post1526.py's bytes table at its labels. Writes *.tmp beside the files; the caller renames them over."""
import pathlib
import sys

d = pathlib.Path(sys.argv[1])
s = (d / "chain1526.sh").read_text()
hdr = """#!/bin/bash
# chain1526b.sh <head commit H> <base commit B>
# The 5 s text pair of the UNCHANGED line, on its own: chain1526.sh's jobs 8 and 10 (231, 236) rendered the 5 s clip
# third in a process, after two 10 s clips, and the vocoder refused it on head and base alike ("audio CCL is not
# prepared for this decoder/shape; warm before capture": a new audio shape while another shape's trace is live).
# Here the clip is the only one of its process. Same loop as chain1526.sh (chain_job, state file
# t1526/chain1526b.state, 600 s preemptable jobs, one in the line at a time), two jobs:
#    1 u5   H flashon-u5   seed 44: 5 s text (mo), served keys
#    2 b5   B flashon-b5   the same at the base
#    BYTES post1526.py bytes -> /home/smarton/fasth3/data/t1526/BYTES.txt (all six rows again)
# It keeps RESULT.txt, GAIN.txt and DENSE.txt of chain1526.sh and writes RESULT-b.txt, last line `CHAIN1526B DONE`.
#   ttp detach chain1526b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1526/chain1526b.sh <H> <B>
"""
s = hdr + s[s.index("set -o pipefail") :]


def rep(old, new):
    global s
    assert old in s, old
    s = s.replace(old, new)


rep("N=chain1526;", "N=chain1526b;")
rep('grep -q "chain1526.sh "', 'grep -q "chain1526b.sh "')
rep('echo "chain1526: no', 'echo "chain1526b: no')
rep("rm -f $R/RESULT.txt\n", "")
rep('GAIN="GAIN not-run";', 'GAIN="GAIN PASS (chain1526.sh)";')
rep("B15=$U15,mos-n362-f6-t-s44\n", "B15=$U15,mos-n362-f6-t-s44\nU5=mos-n124-f6-t-s44\n")
a = s.index("arms 3<<EOF")
b = s.index("# BYTES and the DENSE2 rows")
table = (
    "arms 3<<EOF\n"
    "u5 $HEAD flashon-u5 $U5 Flash 5 s text at the head, seed 44, alone in its process\n"
    "b5 $BASE flashon-b5 $U5 Flash 5 s text at the base, seed 44, alone in its process\n"
    "EOF\n"
)
s = s[:a] + table + s[b:]
rep(
    "# BYTES and the DENSE2 rows: model-free, only when the arms after the gate ran.",
    "# BYTES: model-free, all six rows again.",
)
rep("  rm -f $R/BYTES.txt $R/DENSE.txt\n  cpu $D/gain1526.py dense || true\n", "  rm -f $R/BYTES.txt\n")
a = s.index("T=$R/RESULT.txt.tmp")
tail = """T=$R/RESULT-b.txt.tmp
{ echo "CHAIN1526B (head $HEAD, base $BASE): the 5 s text pair of the UNCHANGED line, each clip alone in its process"
  echo "jobs (id, status, exit):"; cat $D/$N.results 2>/dev/null
  echo "arms (0 = the plan is kept):$SUMMARY; chain fail=$FAIL $(now)"
  if [ -e $R/BYTES.txt ]; then cat $R/BYTES.txt; else echo "BYTES: not run"; fi
  [ ! -e $D/$N.safety_stop ] || { echo "safety stop:"; cat $D/$N.safety_stop; }
  echo "CHAIN1526B DONE"; } > $T
mv $T $R/RESULT-b.txt
ENDED=1
say "chain done fail=$FAIL:$SUMMARY"
"""
s = s[:a] + tail
(d / "chain1526b.sh.tmp").write_text(s)

p = (d / "post1526.py").read_text()
old = '("mos-n124-f6-t-s44", "flashon-u10", "flashon-b10", "5 s text"),'
assert old in p
p = p.replace(old, '("mos-n124-f6-t-s44", "flashon-u5", "flashon-b5", "5 s text"),  # alone in its process')
(d / "post1526.py.tmp").write_text(p)
