#!/bin/bash
# after-bc.sh [bound seconds]: run detached only (ttp detach afterbc --idle-ok "waits on the blx04 broker" -- bash tt-project/t1226/after-bc.sh).
# Waits for chain1226a to end (its .done file), then on the CPU: the client exports of each chain's last clip, the measure of
# every row, the stills, the same-noise pair and task 1220's refold. Sends nothing. No device, no model.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1226
OUT=/home/smarton/fasth3/private/lx-chain-runaway/t1226
cd "$ROOT" || exit 1
bound=$(( $(date +%s) + ${1:-14400} ))
while [ ! -e "$T/chain1226a.done" ]; do
  [ "$(date +%s)" -ge "$bound" ] && { echo "after-bc: time bound reached, the chain has not ended"; exit 3; }
  sleep 30
done
echo "after-bc: chain ended (fail=$(cat "$T/chain1226a.done")) at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"
fold() { tt-project/harness/bin/fasth3-cpu bash -c "source $ROOT/python_env/bin/activate && PYTHONDONTWRITEBYTECODE=1 python tt-project/t1226/fold1226.py $*"; }
mkdir -p "$OUT"
fold export lxhc-mlev085-k16 lxhc-ex6_a-k8 lxhc-ex6_mlev085-k8 || echo "after-bc: export failed"
fold measure > "$OUT/.rows-all.new" 2>&1; rc=$?
[ $rc = 0 ] && mv "$OUT/.rows-all.new" "$OUT/rows-all.txt" && cat "$OUT/rows-all.txt" || { echo "after-bc: measure failed"; cat "$OUT/.rows-all.new"; }
fold sheets ex6-a ex6-mlev085 || echo "after-bc: sheets failed"
fold pair || echo "after-bc: pair failed"
tt-project/harness/bin/fasth3-cpu bash tt-project/t1226/refold1226.sh > "$OUT/refold1226.log" 2>&1 || echo "after-bc: refold failed"
tail -n 3 "$OUT/refold1226.log"
echo "after-bc: done at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z') (measure rc $rc)"
exit $rc
