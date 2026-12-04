#!/bin/bash
# auto1296.sh <rc file of the timing run>: waits for the timing run to end, sizes the three forms (feas1296.py writes
# FEASIBILITY.txt and decision.json) and runs the largest form the cap allows (chain1296.sh). CPU only. Exit 3: no form
# fits; 4: the timing run needs a read; 5: the timing run failed or never ended.
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=$ROOT/tt-project/t1296
B=/home/smarton/fasth3/data/t1296
RC=$1
if [ ! -s "$B/decision.json" ]; then
  n=0
  while [ ! -s "$RC" ]; do
    sleep 20; n=$((n + 1))
    if [ $n -gt 360 ]; then echo "the timing run has not ended after 2 h"; exit 5; fi
  done
  rc=$(tr -dc '0-9' < "$RC" | head -c 3)
  if [ "$rc" != 0 ]; then echo "the timing run ended with exit $rc"; exit 5; fi
fi
OUT=$(/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I "$D/feas1296.py"); rc=$?
echo "$OUT" | tail -n 3
LINE=$(echo "$OUT" | grep '^DECISION ' | tail -n 1)
( cd "$ROOT" && ttp note "task #1296: sizes of the three forms written (/home/smarton/fasth3/private/lx-ref-dark/cpu/FEASIBILITY.txt); $(echo "$OUT" | tail -n 2 | head -n 1 | head -c 300)" ) >> "$B/notes.log" 2>&1 || true
[ $rc -eq 0 ] || exit $rc
set -- $LINE
exec "$D/chain1296.sh" "$2" "$3"
