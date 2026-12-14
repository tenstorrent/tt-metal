#!/bin/bash
# push1862.sh: the landing step of task 1862, once a spill host can take the push's checks.
# It sends the note to ltx-rt-mac (order 5689) and then starts `ttp push --detach` from the land worktree.
# Run it from a worker run of task 1862 (it needs the run's ttp context). Exit 75: no spill host yet, nothing sent.
set -u
ROOT=/home/smarton/fasth3/tt-metal
LAND=$ROOT/tt-project/worktrees/t1862-land
TASK=$ROOT/tt-project/worktrees/t1862
HEAD=cfce12888e58c3c4ad3cd104fcbef91d12ac13e3
OUT=/home/smarton/fasth3/data/flash-ref-overhead/jobs
[ "$(git -C "$LAND" rev-parse HEAD)" = "$HEAD" ] || { echo "push1862: the land head is not $HEAD"; exit 2; }
[ -z "$(git -C "$LAND" status --porcelain)" ] || { echo "push1862: the land worktree is not clean"; exit 2; }
[ -e "$OUT/t1862-push.marker" ] && { echo "push1862: already started: $(cat "$OUT/t1862-push.marker")"; exit 0; }
ok=
for h in yyz2-d30u08 yyz2-c21u08; do
  if "$ROOT/tt-project/harness/bin/fasth3-checks-spill-pre" "$h" > "$OUT/t1862-pre-$h.txt" 2>&1; then ok=$h; break; fi
done
[ -n "$ok" ] || { echo "push1862: no spill host takes checks now: $(tail -1 "$OUT/t1862-pre-yyz2-d30u08.txt" | cut -c1-200)"; exit 75; }
T=$(TZ=America/Los_Angeles date -d '+2 minutes' +%H:%M)
TEXT=$(sed "s/PUSHTIME/$T/" "$TASK/scratch/note-mac.txt")
[ "${#TEXT}" -le 1000 ] || { echo "push1862: the note has ${#TEXT} characters"; exit 2; }
cd "$ROOT" && ttp note --reply a63c65cbf6b9ebc4 "$TEXT" > "$OUT/t1862-note-mac.out" 2>&1 || { echo "push1862: the note was not sent: $(tail -1 "$OUT/t1862-note-mac.out")"; exit 3; }
echo "push1862: note to ltx-rt-mac: $(tail -2 "$OUT/t1862-note-mac.out" | tr '\n' ' ' | cut -c1-300)"
cd "$LAND" && ttp push --detach > "$OUT/t1862-push.out" 2>&1; rc=$?
tail -4 "$OUT/t1862-push.out" | cut -c1-400
[ $rc = 0 ] && grep -o 'ttp push --result [^"]*' "$OUT/t1862-push.out" | head -1 > "$OUT/t1862-push.marker"
exit $rc
