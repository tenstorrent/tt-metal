#!/bin/bash
# run-e.sh [bound seconds]: arm (e) of task #1226 (coordinator's update of 05:00 PST 12-03): the pick on ex4 with a second
# seed list (144-151), 8 clips. Run detached only:
#   ttp detach chain1226e --idle-ok "waits on the blx04 broker" -- bash tt-project/t1226/run-e.sh
# Order of the update: after (a)-(c) and only if (a) holds. (a) holds by RULE-EXT.txt (rows-a.txt, the look of 05:17 PST), so
# this waits for chain1226a to end with every clip of (b) and (c) kept, then runs chain1226e (at most 2 jobs: the second
# only after a preempt or a part-kept plan), then on the CPU: clip 8's client export, the row and the stills. Sends nothing.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1226
K=/home/smarton/fasth3/data/t1226/out/lxhc
OUT=/home/smarton/fasth3/private/lx-chain-runaway/t1226
cd "$ROOT" || exit 1
bound=$(( $(date +%s) + ${1:-14400} ))
while [ ! -e "$T/chain1226a.done" ]; do
  [ "$(date +%s)" -ge "$bound" ] && { echo "run-e: time bound reached, chain1226a has not ended: (e) not started"; exit 3; }
  sleep 30
done
if [ "$(cat "$T/chain1226a.done")" != 0 ] || [ ! -e "$K/lxhc-ex6_a-k8.json" ] || [ ! -e "$K/lxhc-ex6_mlev085-k8.json" ]; then
  echo "run-e: chain1226a ended fail=$(cat "$T/chain1226a.done") or a clip of (b)/(c) is missing: (e) not started"; exit 4
fi
echo "run-e: (a)-(c) kept; chain1226e starts at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"
bash "$T/chain1226.sh" chain1226e lxhc "$(cat "$T/plan-e.txt")" - 2
echo "run-e: chain1226e ended (fail=$(cat "$T/chain1226e.done" 2>/dev/null)) at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"
[ -e "$K/lxhc-s2_mlev085-k8.json" ] || { echo "run-e: clip 8 of (e) is not kept: no row"; exit 5; }
fold() { tt-project/harness/bin/fasth3-cpu bash -c "source $ROOT/python_env/bin/activate && PYTHONDONTWRITEBYTECODE=1 python tt-project/t1226/fold1226.py $*"; }
fold export lxhc-s2_mlev085-k8 || { echo "run-e: export failed"; exit 6; }
fold measure ex4-s2-mlev085 > "$OUT/.rows-e.new" 2>&1; rc=$?
[ $rc = 0 ] && mv "$OUT/.rows-e.new" "$OUT/rows-e.txt" && cat "$OUT/rows-e.txt" || { echo "run-e: measure failed"; cat "$OUT/.rows-e.new"; exit 7; }
fold sheets ex4-s2-mlev085 || echo "run-e: sheets failed"
echo "run-e: done at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"
exit 0
