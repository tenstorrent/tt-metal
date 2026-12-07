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
# a model-free note as soon as the files exist (order o569: the page does not wait for the look or the other scene)
N=$(ls "$R/pairs" 2>/dev/null | grep -c "^$(sed -n "s/^$S=//p" <<< $'hh=hedgehog\nmo=motion')-[LT]-s[0-9]*\.mp4$")
if [ "${T1427_NOTE:-1}" = 1 ] && [ "$N" -gt 0 ] && [ ! -e "$D/filesnote-$S" ]; then
  SC=$(sed -n "s/^$S=//p" <<< $'hh=hedgehog\nmo=motion')
  ttp note "t1427 FILES cell-rerender $SC (model-free, before the look): $N colour pairs, dense left and arm right, $R/pairs/$SC-{L,T}-s{44,42,43}.mp4, each with -diff.mp4 (frame diff x8) and -stack.mp4 (colour over diff); single clips $R/clips/; 2x crops $R/crops/; table $R/table-$S.txt (post step rc $rc). The rule's verdict and the ROWS note follow." \
    > /dev/null 2>&1 && touch "$D/filesnote-$S" || true
fi
say "done rc $rc"
exit $rc
