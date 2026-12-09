"""Writes chain1584.sh from `sed s/1560/1584/g t1560/chain1560.sh` (argv 1 -> argv 2): each replacement matches once."""
import sys

L = open(sys.argv[1]).read().split("\n")
assert L[1].startswith("# chain1584.sh") and L[9].startswith("set -o pipefail"), (L[1], L[9])
head = """#!/bin/bash
# chain1584.sh <commit>
# Task 1584's copy of t1560/chain1560.sh: Flash's own rung 109568 (text requests) on the five in-range shapes
# besides 15 s 1344x768, each a warm-up clip and the seed-44 mo row clip, rung on (served keys) and off
# (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load), on the shared build (run1584.sh):
#    on15  flashon-t1584-15   15 s 768x1344, 15 s 1536x672          off15 flashoff-t1584-15  the same
#    on14  flashon-t1584-14   14 s 1344x768, 768x1344, 1536x672     off14 flashoff-t1584-14  the same
# 4 jobs in all (a preempted job with no new clip does not count, twice at most); a 15 s arm may take 2 jobs, a
# 14 s arm 1, and the 14 s arms start only with 2 jobs left. Same loop (chain_job, state file
# t1584/chain1584.state, 600 s preemptable jobs, one in the line at a time). It writes
# /home/smarton/fasth3/data/t1526/RESULT-1584.txt, last line `CHAIN1584 DONE`.
#   ttp detach chain1584 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1584/chain1584.sh 632e733c6260""".split(
    "\n"
)
s = "\n".join(head + L[9:])


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)


rep("N=chain1584; MAXJOBS=3; CAP=${CHAIN1584_CAP:-20};", "N=chain1584; MAXJOBS=2; CAP=${CHAIN1584_CAP:-4};")
i = s.index("MO=wmos-n362")
j = s.index("# One driver:")
s = (
    s[:i]
    + """Z1=z768x1344; Z2=z1536x672
P15=wmos-$Z1-n362-f6-t-s44,mos-$Z1-n362-f6-t-s44,wmos-$Z2-n362-f6-t-s44,mos-$Z2-n362-f6-t-s44
P14=wmos-n345-f6-t-s44,mos-n345-f6-t-s44,wmos-$Z1-n345-f6-t-s44,mos-$Z1-n345-f6-t-s44,wmos-$Z2-n345-f6-t-s44,mos-$Z2-n345-f6-t-s44
"""
    + s[j:]
)
rep('GAIN="no gain step (task 1526 measured it)"', 'GAIN="rows by a later read of task 1584"')
rep(
    """ran() { sort -u $D/$N.$A.ran 2>/dev/null | grep -c . || true; }
ran_all() { cat $D/$N.*.ran 2>/dev/null | sort -u | grep -c . || true; }""",
    """# a job preempted or killed with no new clip is listed in $N.free and does not count (twice at most)
free() { sort -u $D/$N.free 2>/dev/null; echo none; }
ran() { sort -u $D/$N.$A.ran 2>/dev/null | grep -vxFf <(free) | grep -c . || true; }
ran_all() { cat $D/$N.*.ran 2>/dev/null | sort -u | grep -vxFf <(free) | grep -c . || true; }
mp4s() { ls $R/out/$LABEL/*.mp4 2>/dev/null | grep -v -- "/$LABEL-w" | grep -c . || true; }  # row clips, warm-ups left out""",
)
rep(
    """    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
""",
    """    CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0; n0=$(mp4s)
""",
)
rep(
    """    [ "$CHAIN_JOB_EXIT" != 0 ] || break
""",
    """    [ "$CHAIN_JOB_EXIT" != 0 ] || break
    if { [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; } && [ $new = 1 ] && [ "$(mp4s)" = "$n0" ] && [ "$(free | grep -c .)" -lt 3 ]; then
      echo "$CHAIN_JOB_ID" >> $D/$N.free; say "job $CHAIN_JOB_ID was stopped with no new row clip: it does not count"
    fi
""",
)
i = s.index("arms 3<<EOF")
j = s.index("T=$R/RESULT-1584.txt.tmp")
s = (
    s[:i]
    + """MAXJOBS=2
arms 3<<EOF
on15 $HEAD flashon-t1584-15 $P15 Flash 15 s text mo at 768x1344 and 1536x672, served keys (rung 109568)
off15 $HEAD flashoff-t1584-15 $P15 the same with MINIMAX_H3_AGMM_TABLE_FLOOR=0 (111616)
EOF
MAXJOBS=1; A=none
if [ $STOP = 0 ] && [ $((CAP - $(ran_all))) -ge 2 ]; then
arms 3<<EOF
on14 $HEAD flashon-t1584-14 $P14 Flash 14 s text mo at 1344x768, 768x1344 and 1536x672, served keys (rung 109568)
off14 $HEAD flashoff-t1584-14 $P14 the same with MINIMAX_H3_AGMM_TABLE_FLOOR=0 (111616)
EOF
else
  SUMMARY="$SUMMARY on14=not-run off14=not-run"; say "14 s arms not run: $(ran_all) of $CAP jobs used, stop=$STOP"
fi
"""
    + s[j:]
)
rep(
    """{ echo "CHAIN1584 (landing head $HEAD): 15 s text mo ON against the clips task 1526 measured\"""",
    """{ echo "CHAIN1584 ($HEAD): five Flash text shapes, rung 109568 on and off, mo seed 44\"""",
)
rep(
    """  if [ -e $R/BYTES-1584.txt ]; then cat $R/BYTES-1584.txt; else echo "BYTES-C: not run"; fi
""",
    """  echo "jobs counted: $(ran_all) of $CAP; not counted (no new clip): $(free | grep -vx none | paste -sd' ' -)"
""",
)
rep(
    "set -o pipefail\n",
    """set -o pipefail
# blx04 is the last resort (bin/fasth3-blx04-last-resort): why these jobs run here and not on exabox.
export FASTH3_BLX04_REASON="${FASTH3_BLX04_REASON:-coordinator order of 00:13 EST 12-09 (turn 6005.7): exabox bh_wan_machines has no free node; read about 00:26 EST: 5 drained, 2 allocated, 1 idle with 10 jobs pending}"
""",
)
open(sys.argv[2], "w").write(s)
print("ok")
