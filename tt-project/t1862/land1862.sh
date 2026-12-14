#!/bin/bash
# land1862.sh: the landing step of task 1862, once its spec has a landing line that `ttp push` reads.
# Run it from a worker run of task 1862 (it needs the run's ttp context). It checks the land head and the tip of
# ltx-rt, sends ltx-rt-mac one line with the real push time (order 5689) and starts `ttp push --detach` in the land
# worktree. A failed check sends nothing.
# Exit 0: the push is started (marker and retry_when printed). 3: the tip of ltx-rt moved: a standard run rebases,
# runs the CPU test, the review lane and the device check on the new head first. 75: the spec has no landing line
# yet. Any other code: ttp push's own (2 or 6 refused, 4 a check failed, 5 the branch kept moving).
set -u
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
LAND=$ROOT/tt-project/worktrees/t1862-land
TASK=$ROOT/tt-project/worktrees/t1862
HEAD=cfce12888e58c3c4ad3cd104fcbef91d12ac13e3
TIP=bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae
OUT=/home/smarton/fasth3/data/flash-ref-overhead/jobs
[ "$(git -C "$LAND" rev-parse HEAD)" = "$HEAD" ] || { echo "land1862: the land head is not $HEAD"; exit 2; }
[ -z "$(git -C "$LAND" status --porcelain)" ] || { echo "land1862: the land worktree is not clean"; exit 2; }
[ -e "$OUT/t1862-land.marker" ] && { echo "land1862: already started: $(cat "$OUT/t1862-land.marker")"; exit 0; }
python3 "$TASK/tt-project/t1862/landline1862.py" || exit 75
git -C "$LAND" fetch -q origin ltx-rt || { echo "land1862: the fetch of ltx-rt failed"; exit 1; }
now=$(git -C "$LAND" rev-parse origin/ltx-rt)
[ "$now" = "$TIP" ] || { echo "land1862: origin/ltx-rt moved to $now: rebase, CPU test, review lane and device check first"; exit 3; }
T=$(TZ=America/Los_Angeles date +%H:%M)
TEXT="FastH3 task 1862 starts ttp push of commit $HEAD to ltx-rt now, $T PST (the push runs our checks first, so it lands in about half an hour). It is the Flash change of my notes 5d94a17c313b7657 and 61461fc64fcbcd5b: a picture-sheet job of 4 forwards reads the block table without its floor; files models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py and its test. Other Flash jobs are byte-equal. [Authored by AI]"
cd "$TASK" && "$TTP" note --reply a63c65cbf6b9ebc4 "$TEXT" > "$OUT/t1862-land-note.out" 2>&1 \
  || { echo "land1862: the note to ltx-rt-mac was not sent: $(tail -1 "$OUT/t1862-land-note.out" | cut -c1-200)"; exit 1; }
echo "land1862: note to ltx-rt-mac: $(tail -1 "$OUT/t1862-land-note.out" | cut -c1-120)"
cd "$LAND" && "$TTP" push --detach > "$OUT/t1862-land-push.out" 2>&1; rc=$?
tail -6 "$OUT/t1862-land-push.out" | cut -c1-400
[ $rc = 0 ] && grep -E '^(marker|retry_when):' "$OUT/t1862-land-push.out" > "$OUT/t1862-land.marker"
[ $rc = 0 ] || echo "land1862: ttp push ended $rc at $T PST: tell ltx-rt-mac the push did not start"
exit $rc
