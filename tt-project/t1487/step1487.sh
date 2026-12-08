#!/bin/bash
# step1487.sh: the one command of a worker run of task 1487 after run 5583. It does every step that can be done now,
# in order, each once, and its last line says what the hand-off waits on:
#   push 1 (first commit) once GitHub answers -> when it is on origin/ltx-rt its notes (notes1487.sh 1) -> push 2
#   (second commit) -> when it is on origin/ltx-rt its notes (notes1487.sh 2) -> "both landed".
# Run by a worker run (the push gate reads $TTP_RUN_DIR). Safe to run twice.
# Exit 0: a step was done or nothing is left; the last line starts with WAIT (hand off waiting, retry_when
#   `bash <this folder>/wake1487.sh`, wake tier light, next step this command) or with LANDED (both commits are on
#   ltx-rt and their notes are sent: do the end steps of NOTES.md and hand off done).
# 3: a push ended without landing: read its log (the path is printed) and judge it at standard tier; never go around
#   the checks. 4: VBench drop over 0.02, tell the coordinator before push 2. 5: a note or a push start failed. 6: no $TTP_RUN_DIR. 75: GitHub from blx04 refuses.
D=$(cd "$(dirname "$0")" && pwd); TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run"; exit 6; }
# The notes' VBench sentence, once every row is scored (vb1487.py; pass lines: RULE.txt addendum of 05:26 PST 12-08).
if [ ! -s $D/vbench.line ]; then
  L=$(python3 -I $D/vb1487.py --line 2>/dev/null); rc=$?
  if [ $rc = 0 ] || [ $rc = 4 ]; then echo "$L" > $D/vbench.line.new && mv $D/vbench.line.new $D/vbench.line; fi
fi
for N in 1 2; do
  if ! grep -q '^obligation ' $D/notes$N.sent 2>/dev/null; then
    # a push that lost its 900 s turn on the push lock (exit 75) is a retry: its marker is set aside
    if [ -s $D/push$N.marker ] && $TTP push --result "$(cat $D/push$N.marker)" 2>&1 | grep -F "not pushed (exit 75)" >/dev/null; then
      mv $D/push$N.marker $D/push$N.marker.lost-turn.$(date +%s)
    fi
    if [ ! -s $D/push$N.marker ]; then
      if [ $N = 2 ] && [ ! -e $D/vbench.told ]; then
        python3 -I $D/vb1487.py --line >/dev/null 2>&1
        [ $? != 4 ] || { echo "VBench: an arm is over 0.02 below its twin (python3 -I $D/vb1487.py). Rule V-2: tell the coordinator before the second push (standard tier), then touch $D/vbench.told and run this again"; exit 4; }
      fi
      bash $D/push1487.sh $N; rc=$?
      [ $rc = 0 ] || { echo "push1487.sh $N: rc $rc"; exit $rc; }
      echo "WAIT on push $N of task 1487 (bash $D/wake1487.sh)"; exit 0
    fi
    $TTP push --result "$(cat $D/push$N.marker)" --pushed >/dev/null 2>&1; rc=$?
    if [ $rc = 1 ]; then echo "WAIT on push $N of task 1487, still running (bash $D/wake1487.sh)"; exit 0; fi
    if [ $rc != 0 ]; then
      echo "push $N ended without landing (ttp push --result --pushed rc $rc):"
      $TTP push --result "$(cat $D/push$N.marker)" 2>&1 | tail -25
      echo "judge it; after a fix of the cause: mv $D/push$N.marker $D/push$N.marker.failed and run this again"; exit 3
    fi
    bash $D/notes1487.sh $N; rc=$?
    [ $rc = 0 ] || { echo "notes1487.sh $N: rc $rc"; exit $rc; }
  fi
done
echo "LANDED: both commits of task 1487 are on origin/ltx-rt and their notes are sent ($D/notes1.sent, $D/notes2.sent)"
