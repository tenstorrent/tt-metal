#!/bin/bash
# land-default.sh: the step after task #1327's default-path runs (blx04 jobs of labels df2 and ed2).
# The daemon runs it from the project root once both chains ended (the hand-off's on_pass_cmd).
# It judges the runs (judge_default.py), checks that the reviewed head is still what would land on an
# unmoved ltx-rt, and starts the push with `ttp push --detach`. Safe to run twice: a recorded push
# marker ends it at once. Exit 0 only when a push was started (now or before); every other exit wakes
# the task with this output. It writes only under /home/smarton/fasth3/data/t1327/land.
set -u
ROOT=/home/smarton/fasth3/tt-metal
WT=$ROOT/tt-project/worktrees/t1327
TTP=$ROOT/tt-project/harness/bin/ttp
WANT=97b1dfc1ca7c6d170327f7be71a1a0a854eeb7d0   # the head the checks, the review and jobs df2/ed2 ran on
BASE=91179de6a19a                                # ltx-rt's tip under it
OUT=/home/smarton/fasth3/data/t1327/land
mkdir -p "$OUT" || exit 2
if [ -s "$OUT/push.marker" ]; then
    echo "land-default: push already started: $(cat "$OUT/push.marker")"
    exit 0
fi
cd "$ROOT" || exit 2
python3 tt-project/t1327/judge_default.py > "$OUT/judge-default.out" 2>&1
rc=$?
tail -n 20 "$OUT/judge-default.out" | cut -c1-330
[ "$rc" -eq 0 ] || { echo "land-default: judge_default.py exit $rc: no push"; exit 10; }
# A gross slowdown of the default path stops the push for a look: a timed decode over 0.3 s above its 32 arm.
python3 - "$OUT/judge-default.out" <<'PY' || exit 11
import re
import sys

slow = []
for line in open(sys.argv[1]):
    m = re.search(r" decode ([0-9.]+) s \(32 arm ([0-9.]+)\) timed True", line)
    if m and float(m.group(1)) > float(m.group(2)) + 0.3:
        slow.append(line.strip()[:220])
if slow:
    print("land-default: timed default-path decode over 0.3 s above its 32 arm: no push", *slow, sep="\n")
    sys.exit(1)
PY
head=$(git -C "$WT" rev-parse HEAD)
[ "$head" = "$WANT" ] || { echo "land-default: worktree head $head is not the reviewed $WANT: no push"; exit 12; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "land-default: worktree has uncommitted changes: no push"; exit 13; }
tip=$(timeout 60 git -C "$WT" ls-remote origin refs/heads/ltx-rt | cut -f1)
case "$tip" in
    "$BASE"*) ;;
    "") echo "land-default: could not read ltx-rt's tip from origin: no push"; exit 14 ;;
    *) echo "land-default: ltx-rt moved to $tip; jobs df2/ed2 ran on $WANT over $BASE, so the landing head would differ: no push"; exit 15 ;;
esac
cd "$WT" || exit 2
"$TTP" push --detach > "$OUT/push-start.out" 2>&1
rc=$?
tail -n 12 "$OUT/push-start.out" | cut -c1-300
[ "$rc" -eq 0 ] || { echo "land-default: ttp push --detach exit $rc"; exit 16; }
marker=$(sed -n 's/^marker: //p' "$OUT/push-start.out" | tail -n 1)
[ -n "$marker" ] || { echo "land-default: ttp push --detach printed no marker"; exit 17; }
printf '%s\n' "$marker" > "$OUT/push.marker.tmp" && mv "$OUT/push.marker.tmp" "$OUT/push.marker" || exit 18
"$TTP" note "default-path runs df2 and ed2 pass on 97b1dfc1ca7c (every clip decodes at 32 with the env unset and equals its judged clip); push to ltx-rt started, marker $marker" > /dev/null 2>&1
exit 0
