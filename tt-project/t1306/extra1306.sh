#!/usr/bin/env bash
# Task 1306, run 4824: the extra read (observations outside RULE-BLOCKS.txt) from the saves on disk, after the chain
# cpu1306 has ended (its final reader keeps the task's CPU place first). CPU only, through fasth3-cpu; no device.
set -u
ROOT=/home/smarton/fasth3/tt-metal
RC=$ROOT/tt-project/state/runs/4751/cpu1306.rc
V=/home/smarton/fasth3/data/t1124/venv-ref
O=/home/smarton/fasth3/data/t1306/cpu
PRIV=/home/smarton/fasth3/private/lx-ref-dark/blocks
n=0
while [ ! -e "$RC" ]; do
  n=$((n + 1)); [ $((n % 30)) -eq 1 ] && echo "$(TZ=America/Los_Angeles date '+%H:%M:%S %Z') waits for the chain cpu1306 to end"
  [ "$n" -gt 540 ] && { echo "the chain did not end in 3 h: stop"; exit 3; }
  sleep 20
done
echo "$(TZ=America/Los_Angeles date '+%H:%M:%S %Z') chain cpu1306 ended: $(head -c 20 "$RC")"
"$ROOT/tt-project/harness/bin/fasth3-cpu" "$V/bin/python" -I "$ROOT/tt-project/t1306/extra1306.py" \
  --cpu "$O/blocks" --dev /home/smarton/fasth3/data/t1306/blocks/dev --out "$O/read/EXTRA-BLOCKS.txt"
rc=$?
[ "$rc" -eq 0 ] && cp "$O/read/EXTRA-BLOCKS.txt" "$PRIV/EXTRA-BLOCKS.txt"
echo "$(TZ=America/Los_Angeles date '+%H:%M:%S %Z') extra read ended: $rc"
exit "$rc"
