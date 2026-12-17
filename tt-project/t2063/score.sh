#!/bin/bash
# Task 2063: CPU scoring of task 2062's 12 single clips (srv, fast31a, e41, e51 x seeds 42-44; e31cs is
# byte-equal to fast31a) on the project host's scoring places, as the coordinator's route change of
# 05:27 PST 12-17 orders. Every scoring process starts through fasth3-score (its places keep the cap of 4).
# One call = one list loop, one clip at a time; three detached calls share list-vb.txt (a row another
# call holds is skipped), so one of the 4 places stays free for other tasks' rows.
# Gate: the pilot row (one clip, one quick dimension) must give a VB line before a call takes the 12 rows.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t2063
D=/home/smarton/fasth3/data/t2063/score
SCORE=tt-project/harness/bin/fasth3-score
WHY="task 2063, coordinator's route change 05:27 PST 12-17: Beanfield scoring hosts unreachable, VBench rows of task 2062's single clips on the project host's CPUs, cap 4"
stamp() { echo "$1 $(date +%s) $(TZ=America/Los_Angeles date '+%H:%M:%S %Z') load $(cut -d' ' -f1-3 /proc/loadavg) call ${2:-}" >> "$D/times.txt"; }
flock "$D/pilot.lock" "$SCORE" --blx04 "$WHY" --local --list "$T/list-pilot.txt"
rc=$?
grep -q '^VB {.*"subject_consistency"' "$D/pilot-srv-s42.log" 2> /dev/null || {
  echo "score.sh: the pilot row gave no VB line (rc $rc): the 12 rows are not started"
  stamp pilot-failed "$$"
  exit 3
}
stamp start "$$"
"$SCORE" --blx04 "$WHY" --local --list "$T/list-vb.txt"
rc=$?
stamp "end rc=$rc" "$$"
exit $rc
