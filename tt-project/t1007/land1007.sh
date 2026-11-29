#!/bin/bash
# t1007: once the default-path chain (god1007.sh, chain name <name>) has ended 0 and its clip on <sha> ran the Sol
# schedule with H3_SOL_ATTN unset, land the task worktree's head (the one code commit: Mystic 0.25 reference jobs at
# 4 steps run Sol by default up to 15 s) on ltx-rt, and the minute it is there (user msg #1423) post the landing, the
# reply to sulphur and the o93 and o225 records. From t999's land999.sh.
#   land1007.sh <full sha the chain tested> <task run dir> [chain name, default e]
# Run detached from the task run (the review lane's verdict of that head is in that run's folder):
#   ttp detach land1007 --idle-ok "waits on the blx04 chain, then the push queue and its checks" -- bash land1007.sh <sha> <run dir>
# Exit 0: landed and posted, land1007.sha written. 3: the default-path clip is missing or did not run Sol, or the
# worktree is not the tested head (nothing pushed). 4: the push ended without landing. 6: ltx-rt has a new commit in
# the H3 pipeline folder or the two test files (nothing pushed: rebase, host tests, checks and the lane again).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t1007; T=$P/harness/bin/ttp
D=$P/t1007; R=/home/smarton/fasth3/data/t1007; SHA=${1:?full sha}; RUN=${2:?run dir}; N=${3:-e}; S12=${SHA:0:12}
CELL=mystic025-r2v5-15s-4-portrait
SUBJ='Mystic 0.25 reference jobs at 4 steps run Sol-Attn by default up to 15 s'
fail() { echo "$2"; echo "$1 $2" > $D/land1007.fail; $T progress report failure --key t1007-land "$2" || true; exit "$1"; }
rm -f $D/land1007.fail
until [ -e "$D/chain1007$N.done" ] || [ -s "$RUN/chain1007$N.rc" ]; do sleep 30; done
n=0; until [ -s "$RUN/chain1007$N.rc" ] || [ $n -ge 6 ]; do n=$((n + 1)); sleep 10; done
cat "$D/chain1007$N.results" 2> /dev/null
[ "$(cat "$D/chain1007$N.done" 2> /dev/null)" = 0 ] || fail 3 "chain1007$N (default-path clip of $S12) did not end 0: nothing pushed"
row=$(python3 -I - "$R/out025-$S12/$CELL/results.jsonl" << 'PY'
import json, sys
ok = []
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("arm") != "default" or "H3_SOL_ATTN" in (r.get("env") or {}):
        continue
    if int(r.get("frames", 0)) == 362 and str(r.get("sol", "")).startswith("SolSchedule(tau=1.13, dense_steps=3") \
            and int(r.get("sparse_forwards", 0)) == 1 and r.get("sol_flags") == "ddds":
        ok.append(r)
if not ok:
    sys.exit(1)
r = ([x for x in ok if x.get("kind") != "warm"] or ok)[-1]
print(f"job {r.get('job')}, {r.get('kind')} clip, {float(r['wall_s']):.2f} s")
PY
) || fail 3 "no clip of arm default on $S12 ran the Sol schedule (362 frames, 3 dense steps, 1 sparse forward) with H3_SOL_ATTN unset: nothing pushed"
echo "default-path clip: $row"
cd $W || exit 3
[ -z "$(git status --porcelain)" ] && [ "$(git rev-parse HEAD)" = "$SHA" ] ||
  fail 3 "the worktree is not clean at the tested $S12: $(git log -1 --format='%h %s')"
git fetch -q origin ltx-rt
moved=$(git diff --name-only HEAD~1 origin/ltx-rt -- models/tt_dit/pipelines/minimax_h3 \
  models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py \
  models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py | head -3 | paste -sd' ')
[ -z "$moved" ] || fail 6 "ltx-rt changed $moved since the tested base: nothing pushed, the head needs its rebase, host tests, checks and review lane again"
out=$($T push --detach 2>&1); rc=$?; echo "$out"
marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
[ -n "$marker" ] || fail 4 "ttp push gave no marker (rc=$rc)"
echo "$marker" > $D/land1007.marker
while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || { $T push --result "$marker" 2>&1 | tail -12; fail 4 "the push of $S12 ended without landing (rc=$r)"; }
git fetch -q origin ltx-rt
sha=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])).get('sha') or '')" "$marker" 2> /dev/null)
{ [ -n "$sha" ] && git merge-base --is-ancestor "$sha" origin/ltx-rt 2> /dev/null; } ||
  sha=$(git log origin/ltx-rt -40 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -d' ' -f1)
[ -n "$sha" ] || fail 4 "pushed, but no commit with this subject on origin/ltx-rt"
s=${sha:0:12}; now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
echo "$sha $now" > $D/land1007.sha; : > $D/land1007.posted
nums='15 s, 5 image references, 3 seeds, dense -> Sol: portrait 768x1344 21.53 -> 20.38 s, landscape 1344x768 20.22 -> 19.28 s'
$T note "landed: $s Mystic 0.25 reference jobs at 4 steps run Sol by default up to 15 s (task 1007, off switch H3_SOL_ATTN=0); $nums; default-path check on $S12 with H3_SOL_ATTN unset: $row, Sol schedule, 1 sparse forward" &&
  echo "landed note posted" >> $D/land1007.posted
text="From ltx-rt $s (landed $now) reference workers on the 0.25 Mystic file (v1tm025) can leave H3_SOL_ATTN unset at 4 steps up to 15 s: the tree turns Sol on by itself for that kind, with the settings you serve (tau 1.13, 3 dense steps). Not covered yet, keep your switch there: 8 steps, text and start-frame jobs at 15 s, and the 0.75 file. Their rows are still rendering; a note follows per kind. Measured on blx04, $nums. VBench subject, background and imaging stay within dense's seed spread in both orientations (portrait means 0.860 -> 0.862, 0.915 -> 0.906, 0.692 -> 0.693; landscape 0.928 -> 0.927, 0.931 -> 0.931, 0.739 -> 0.740). Background-stability ratio Sol over dense: portrait 1.10 and 1.00 (the third seed has no textured static background to measure), landscape 1.04, 0.98, 0.95. Audio after your export: level on 3 of 3 seeds in both, no clipping. Side-by-side frames look the same. Default-path check on the landing commit with H3_SOL_ATTN unset: $row, Sol schedule with 1 sparse forward. Off switch: H3_SOL_ATTN=0. Sheet: /home/smarton/fasth3/private/sol-mystic-15s-sheet/ [Authored by AI]"
[ ${#text} -lt 3900 ] && $T note --reply 77fab95792b0a9ad "$text" && echo "reply to sulphur sent (${#text} characters)" >> $D/land1007.posted
ev="$s on origin/ltx-rt at $now (task 1007): Mystic 0.25 reference jobs at 4 steps run Sol by default up to 15 s; $nums; VBench within dense's seed spread, background ratios 1.10/1.00 and 1.04/0.98/0.95; default-path check on $S12: $row. Open: 8-step reference rows, text and start-frame rows"
for o in o93 o225; do
  { $T obligation progress $o "$ev" || $T obligation progress --task 1007 $o "$ev"; } && echo "$o progress recorded" >> $D/land1007.posted
done
$T progress report result --key t1007-land "landed $s at $now" || true
echo "landed $sha at $now"; cat $D/land1007.posted
