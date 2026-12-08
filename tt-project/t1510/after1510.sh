#!/bin/bash
# Task 1510, after its commit is on origin/ltx-rt: the landed note and the note to sulphur.
# Run inside a worker run (ttp note needs the run's task). Prints what it did; exit 1 while not landed.
set -u
ROOT=/home/smarton/fasth3/tt-metal
HERE=$(cd "$(dirname "$0")" && pwd)
TITLE="minimax_h3: Flash's 15 s first + last rung takes the ring SDPA chunk pair measured there"
git -C "$ROOT" fetch -q origin ltx-rt || { echo "fetch of origin/ltx-rt failed"; exit 1; }
SHA=$(git -C "$ROOT" log origin/ltx-rt -200 --format='%H %s' | grep -F "$TITLE" | head -1 | cut -d' ' -f1)
[ -n "$SHA" ] || { echo "after1510: the commit is not on origin/ltx-rt yet"; exit 1; }
git -C "$ROOT" show "$SHA" --stat --format=%H | grep -q attention_minimax_h3.py || { echo "after1510: $SHA does not touch the attention file"; exit 2; }
DONE="$HERE/after1510.done"
if grep -q "^landed $SHA" "$DONE" 2>/dev/null; then echo "landed note already sent"; else
  ttp note "landed: $SHA Flash's 15 s first + last size takes Q 192 in dense ring attention: 28.83 s against 29.09 s a call (author's table 27.77 s); key MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS, off value 0 (read once per process)" \
    && echo "landed $SHA" >> "$DONE"
fi
if grep -q "^sulphur $SHA" "$DONE" 2>/dev/null; then echo "sulphur note already sent"; else
  TEXT=$(sed "s/@SHA@/$SHA/" "$HERE/sulphur-note.txt")
  [ "${#TEXT}" -lt 4000 ] || { echo "after1510: the sulphur note is ${#TEXT} characters"; exit 2; }
  ttp note --to sulphur "$TEXT" && echo "sulphur $SHA" >> "$DONE"
fi
echo "after1510: sha $SHA; gap table: no row recorded (it counts seconds on the 10 s 10Eros-Max clip, where this commit saves 0 s)"
cat "$DONE"
