#!/bin/bash
# t1007: once land1007.sh has landed the reference/4 commit, land the item folded in from task 1008 (o174) as its own
# commit: the Non-Turbo 6 s image step-cache default covers start-frame jobs only, and warm-up reads the image table
# too. The commit was made and reviewed on the side branch ttp/t1007-stepcache-prep (worktrees/t1007-sc), on top of
# 85abbe68477 (review lane: <run dir>/ponytail-sc.json, pass). Here it is picked onto the task branch at ltx-rt's tip,
# its host tests and `ttp checks` run, and it is pushed; then the landing note, the note to sulphur and o174's record.
#   landsc1007.sh <full sha of the prepared commit> <task run dir>
# Run detached: ttp detach landsc1007 --idle-ok "waits on land1007, then host tests, checks and the push queue" -- bash landsc1007.sh <sha> <run dir>
# Exit 0: landed and posted, landsc1007.sha written. 3: land1007 did not land, or the worktree is not as expected
# (nothing pushed). 5: host tests or checks failed (nothing pushed). 4: the push ended without landing. 6: ltx-rt
# changed one of the commit's three files since the reviewed base, or the pick is not the reviewed patch (nothing
# pushed: a model run picks it by hand and reviews it again).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t1007; T=$P/harness/bin/ttp
D=$P/t1007; C=${1:?full sha of the prepared commit}; RUN=${2:?run dir}
BASE=85abbe68477284f0b89f8dc0493de7e793679cd2
FILES="models/tt_dit/pipelines/minimax_h3/policy.py models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py"
SUBJ='the image step-cache default covers start-frame jobs only'
fail() { echo "$2"; echo "$1 $2" > $D/landsc1007.fail; $T progress report failure --key t1007-landsc "$2" || true; exit "$1"; }
rm -f $D/landsc1007.fail
until [ -s "$RUN/land1007.rc" ]; do sleep 30; done
[ "$(cat "$RUN/land1007.rc")" = 0 ] && [ -s $D/land1007.sha ] || fail 3 "land1007 did not land the reference/4 commit: the step-cache commit ${C:0:12} stays on its side branch"
r4=$(cut -d' ' -f1 $D/land1007.sha)
cd $W || exit 3
[ -z "$(git status --porcelain)" ] || fail 3 "the task worktree is not clean"
git fetch -q origin ltx-rt
git merge-base --is-ancestor "$r4" origin/ltx-rt || fail 3 "the reference/4 landing ${r4:0:12} is not on origin/ltx-rt"
moved=$(git diff --name-only $BASE origin/ltx-rt -- $FILES | paste -sd' ')
[ -z "$moved" ] || fail 6 "ltx-rt changed $moved since the reviewed base: ${C:0:12} needs a pick by hand, host tests and its review again"
if git merge-base --is-ancestor HEAD origin/ltx-rt; then git merge -q --ff-only origin/ltx-rt; else git rebase -q origin/ltx-rt; fi ||
  { git rebase --abort 2> /dev/null; fail 3 "the task branch does not move to origin/ltx-rt's tip"; }
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/ltx-rt)" ] || fail 3 "the task branch holds commits that are not on origin/ltx-rt: $(git log --oneline origin/ltx-rt..HEAD | head -3 | paste -sd';')"
if [ "$(git rev-parse "$C^")" = "$(git rev-parse HEAD)" ]; then git merge -q --ff-only "$C"; else SKIP=check-models-do-not-import-tests git cherry-pick "$C" > /dev/null 2>&1; fi ||
  { git cherry-pick --abort 2> /dev/null; fail 6 "${C:0:12} does not pick cleanly onto $(git rev-parse --short=12 origin/ltx-rt)"; }
pid() { git show "$1" | git patch-id --stable | cut -d' ' -f1; }
[ "$(pid HEAD)" = "$(pid "$C")" ] || { git reset -q --hard origin/ltx-rt; fail 6 "the pick of ${C:0:12} is not the reviewed patch"; }
H=$(git rev-parse HEAD); echo "head $H (pick of ${C:0:12} on $(git rev-parse --short=12 origin/ltx-rt))"
B=$P/worktrees/t889
( source /home/smarton/fasth3/tt-metal/python_env/bin/activate &&
  export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TTP_NO_DEVICE=1 &&
  python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider \
    models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py \
    models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py \
    models/tt_dit/tests/models/minimax_h3/test_decode_order_minimax_h3.py 2>&1 | tail -4 ) ||
  { git reset -q --hard origin/ltx-rt; fail 5 "host tests failed on the pick of ${C:0:12} (log: $RUN/landsc1007.log): nothing pushed"; }
$T checks --target origin/ltx-rt 2>&1 | tail -12 ||
  { git reset -q --hard origin/ltx-rt; fail 5 "ttp checks failed on the pick of ${C:0:12} (log: $RUN/landsc1007.log): nothing pushed"; }
[ "$(git rev-parse HEAD)" = "$H" ] && [ -z "$(git status --porcelain)" ] || fail 3 "the worktree changed under the checks"
out=$($T push --detach 2>&1); rc=$?; echo "$out"
marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
[ -n "$marker" ] || fail 4 "ttp push gave no marker (rc=$rc)"
echo "$marker" > $D/landsc1007.marker
while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || { $T push --result "$marker" 2>&1 | tail -12; fail 4 "the push of ${H:0:12} ended without landing (rc=$r)"; }
git fetch -q origin ltx-rt
sha=$(git log origin/ltx-rt -40 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -d' ' -f1)
[ -n "$sha" ] || fail 4 "pushed, but no commit with this subject on origin/ltx-rt"
s=${sha:0:12}; now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
echo "$sha $now" > $D/landsc1007.sha; : > $D/landsc1007.posted
$T note "landed: $s the Non-Turbo 6 s image step-cache default covers start-frame jobs only (a job with a last frame runs every step again), and warm-up reads the image table too (task 1007, folded from 1008, o174); host tests and checks passed, no device run: the path a last-frame job takes is the one from before cc5324750d4" &&
  echo "landed note posted" >> $D/landsc1007.posted
text="From ltx-rt $s (landed $now) the step-cache default for 10Eros-Max Non-Turbo ('Full steps') image jobs at 6 s covers start-frame jobs only. A job with a last frame, alone or beside a first frame, runs every step again where MINIMAX_H3_STEP_CACHE is unset, so it takes as long as before the default came in (cc5324750d4): those two kinds had no camera-motion row of their own, the pan and tracking pairs of task 1008 were start-frame jobs. Text jobs and start-frame jobs are unchanged, and MINIMAX_H3_STEP_CACHE still sets the cache by hand. Warm-up now reads the image table too; nothing changes for Non-Turbo, which is in both tables with one value. Checked with host tests only, no device run: a last-frame job takes the every-step path it took before the default. Nothing to do on your side. [Authored by AI]"
[ ${#text} -lt 3900 ] && $T note --to sulphur "$text" && echo "note to sulphur sent (${#text} characters)" >> $D/landsc1007.posted
ev="$s on origin/ltx-rt at $now (task 1007, folded from 1008): the Non-Turbo 6 s image step-cache default is limited to start-frame jobs in policy.py with a host test (last-frame and first+last jobs get none), and the pipeline's warm-up reads the image table too; review lane pass on the same patch (${C:0:12})"
{ $T obligation progress o174 "$ev" || $T obligation progress --task 1007 o174 "$ev"; } && echo "o174 progress recorded" >> $D/landsc1007.posted
$T progress report result --key t1007-landsc "landed $s at $now" || true
echo "landed $sha at $now"; cat $D/landsc1007.posted
