#!/bin/bash
# retry_when of task 1457's wait for the fixed land head (read-only, model-free).
# Exit 0 once branch ttp/t1456-flash-land has moved off ddc859a8060c AND task 1456's note
# "ROWS flash land-head fix" is in a run's progress file (its CPU tests, checks and swap job ended on that head).
# Exit 1, with one unchanging line, while either is open. GitHub ssh is not part of it: the push waits on gh-ssh.sh.
P=/home/smarton/fasth3/tt-metal
OLD=ddc859a8060ce242068819d82414155ab47a401f
WAIT="task 1457: waiting on task 1456's fixed land head (branch ttp/t1456-flash-land past ddc859a8060c and its note 'ROWS flash land-head fix')"
new=$(git -C $P rev-parse --verify -q ttp/t1456-flash-land) || { echo "$WAIT"; exit 1; }
[ "$new" = "$OLD" ] && { echo "$WAIT"; exit 1; }
grep -lqE '^[0-9:]{8} [A-Z]{2,4} ROWS flash land-head fix' \
  $P/tt-project/state/runs/55[0-9][0-9]/progress.md $P/tt-project/state/runs/5[6-9][0-9][0-9]/progress.md \
  $P/tt-project/state/runs/[6-9][0-9][0-9][0-9]/progress.md 2>/dev/null || { echo "$WAIT"; exit 1; }
echo "task 1457: land head ${new:0:12} with task 1456's rows note: ready to review"
exit 0
