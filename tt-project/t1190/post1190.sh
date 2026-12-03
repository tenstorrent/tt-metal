#!/bin/bash
# Task 1190: after the CPU run left1190 (cpurun1190.sh) has ended, recover the device's AdaLN tables from the kept
# rows (extras1190.py, listed-only figures) and write BLOCKS-2.txt from left.json (read1190.py). Reads files only:
# no block is run, no device job. fasth3-cpu lets one process of this task run at a time, so the first call below
# waits until the forward has ended.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
W=/home/smarton/fasth3/data/t1190
P=/home/smarton/fasth3/private/lightx2v-text-fwd1/blocks-left
say() { echo "post1190 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
mkdir -p "$W/work" && cd "$W/work" || exit 3
say "waiting for the forward's place (fasth3-cpu)"
"$T/harness/bin/fasth3-cpu" true
if ! grep -q '"complete": true' "$W/cpu-left/left.json" 2>/dev/null; then
  say "left.json is not complete: the forward did not end clean; nothing written"
  tail -n 20 "$W/cpu-left/run.log" 2>/dev/null
  exit 4
fi
say "left.json complete; recovering the tables"
HF_HUB_OFFLINE=1 "$T/harness/bin/fasth3-cpu" "$PY" -I "$T/t1190/extras1190.py" --out "$W/cpu-left/extras.json"
rc=$?
[ $rc -eq 0 ] || say "extras1190.py ended with $rc: BLOCKS-2.txt is written without the recovered tables"
python3 -I "$T/t1190/read1190.py" --out "$P/BLOCKS-2.txt" || { say "read1190.py failed"; exit 5; }
say "done"
exit 0
