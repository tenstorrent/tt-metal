#!/bin/bash
# bg979.sh: background-stability rows (t990/bgstab.py, TOOL v2) for every t979 cell, Sol against dense on the same seeds.
# Rows: /home/smarton/fasth3/data/t979/bg/<cell>.jsonl; pictures: the sheet folder's bg/<cell>/. A rerun resumes.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t979; S=/home/smarton/fasth3/private/sol-mystic-ref-sheet
mkdir -p "$D/bg"
rc=0
for c in mystic-i2v-10s-8 mystic-i2v-10s-4 mystic-r2v-10s-4 mystic-r2v-6s-4 mystic-r2v-4s-4 mystic-r2v-10s-8 \
         mystic-r2v-6s-8 mystic-t2v-10s-8 mystic-t2v-10s-4 turbo-r2v-10s-4 turbo-r2v-6s-4; do
  [ -s "$D/bg/$c.done" ] && continue
  mkdir -p "$S/bg/$c"
  if "$R/tt-project/harness/bin/fasth3-cpu" "$R/python_env/bin/python" "$R/tt-project/t990/bgstab.py" "$D/out/$c" "$D/out/$c" \
      --dense-glob 'dense_s*.mp4' --arm-glob 'sol_s*.mp4' --cell "$c" --out "$D/bg/$c.jsonl" --viz "$S/bg/$c" > "$D/bg/$c.log" 2>&1; then
    wc -l < "$D/bg/$c.jsonl" > "$D/bg/$c.done"; echo "done: $c $(cat "$D/bg/$c.done") rows"
  else
    rc=1; echo "failed: $c: $(tail -1 "$D/bg/$c.log")"
  fi
done
echo "bg979 finished rc=$rc"
exit $rc
