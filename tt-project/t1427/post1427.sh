#!/bin/bash
# post1427.sh <scene label: hh | mo> (FastH3 task 1427): the CPU step after a scene's device job. Raw exports, page
# copies with sound, diff videos, the side-by-side pairs, the rows and the table of one scene. chains1427.sh runs it
# whole under harness/bin/fasth3-cpu (one process at a time, 4 threads, nice 19, CPUs 16-23) and under post.lock.
# Safe to run again: files already made are kept. Writes only under the look folder's 2026-12-07/ and the task's data.
# READY1427
set -uo pipefail
S=${1:?scene label}; P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1427; G=/home/smarton/fasth3/tt-metal
PY=$G/python_env/bin/python
R=${T1427_RES:-/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07}
say() { echo "[post $S] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
mkdir -p "$R/clips" "$R/pairs" "$R/crops" "$R/bg/viz" "$R/vb"
rc=0
for step in export pairs rows; do
  say "$step"
  $PY "$D/measure1427.py" $step "$S" || { say "$step failed"; rc=1; }
done
# background stability, arm against dense (tt-project/t990/bgstab.py; rows already there are skipped)
if [ -s "$R/bg/pairs-$S.txt" ]; then
  say "background"
  $PY "$P/t990/bgstab.py" --pairs "$R/bg/pairs-$S.txt" --out "$R/bg/rows-$S.jsonl" --viz "$R/bg/viz" --cell "$S" \
    > "$R/bg/log-$S.txt" 2>&1 || { say "bgstab failed: $(tail -n 2 "$R/bg/log-$S.txt" | cut -c1-300)"; rc=1; }
fi
say "table"
$PY "$D/measure1427.py" table "$S" > "$R/table-$S.txt.tmp" 2> "$R/table-$S.err" && mv "$R/table-$S.txt.tmp" "$R/table-$S.txt" \
  || { say "table failed: $(tail -n 2 "$R/table-$S.err" | cut -c1-300)"; rc=1; }
say "done rc $rc"
exit $rc
