#!/bin/bash
# after-a.sh [bound seconds]: run detached only (ttp detach aftera --idle-ok "waits on the blx04 broker" -- bash tt-project/t1226/after-a.sh).
# Waits for job (a)'s last clip (lxhc-mlev085-k16.json), then on the CPU: the client export of clip 16, the measure and the
# stills, and send_a.py sends the rows (a note, the one ordered notify, a progress line on o473). No device, no model.
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1226/out/lxhc
T=$ROOT/tt-project/t1226
OUT=/home/smarton/fasth3/private/lx-chain-runaway/t1226
cd "$ROOT" || exit 1
bound=$(( $(date +%s) + ${1:-9000} ))
while [ ! -e "$D/lxhc-mlev085-k16.json" ]; do
  [ -e "$T/chain1226a.done" ] && { echo "after-a: the chain ended without clip 16"; exit 4; }
  [ "$(date +%s)" -ge "$bound" ] && { echo "after-a: time bound reached without clip 16"; exit 3; }
  sleep 20
done
echo "after-a: clip 16 kept at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"
fold() { tt-project/harness/bin/fasth3-cpu bash -c "source $ROOT/python_env/bin/activate && PYTHONDONTWRITEBYTECODE=1 python tt-project/t1226/fold1226.py $*"; }
mkdir -p "$OUT"
fold export lxhc-mlev085-k16 || exit 5
fold measure ex4-mlev085 > "$OUT/.rows-a.new" 2>&1 || { cat "$OUT/.rows-a.new"; exit 6; }
mv "$OUT/.rows-a.new" "$OUT/rows-a.txt"; cat "$OUT/rows-a.txt"
"$ROOT/python_env/bin/python3" -B tt-project/t1226/send_a.py; rc=$?
fold sheets ex4-mlev085 || echo "after-a: sheets failed"
echo "after-a: done at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z') (send rc $rc)"
exit $rc
