#!/bin/bash
# t960: once the 12-shape rerun (chain960c) ended, judge it and, on a pass, land both commits with one push of the
# stacked head and post their notes. Model-free; the worktree stays at the stacked head 61f60ce8cfd1.
#   ttp detach finish960 --idle-ok "waits on the blx04 broker and the push queue" -- bash tt-project/t960/finish960.sh
# Exit 0: both landed and posted. 3: the rerun did not pass (nothing pushed; finish960.judge and chain960c.results say
# why). 4: checks or the push ended without landing. 5: ltx-rt moved in a way a model must judge. 6: waited 8 h.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t960; T=$P/harness/bin/ttp; D=$P/t960; R=/home/smarton/fasth3/data/t960
C1=6a722c89c076db6b676c2b12c375e81c81b44dad; C2=b8c2bb4864918132553ab25226492deffe54ee86
TEST=models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py
say() { echo "[finish960 $(TZ=America/Los_Angeles date '+%H:%M PST')] $*"; }
n=0; until [ -e $D/chain960c.done ]; do n=$((n + 1)); [ $n -le 960 ] || { say "chain960c not done after 8 h"; exit 6; }; sleep 30; done

# 1. the rerun's cells
F=$R/out/one/results.jsonl; [ -e $R/out/one2/results.jsonl ] && F="$F $R/out/one2/results.jsonl"
JOBIDS=$(awk -F'\t' '$2 == "job" {print $3}' $D/chain960c.state | sort -un | paste -sd, -)
python3 -I $D/judge960.py $F > $D/finish960.judge 2>&1; jr=$?
python3 -I $D/table960.py $F > $D/finish960.table 2>&1
if [ "$(cat $D/chain960c.one.end 2>/dev/null)" != ok ] || [ $jr != 0 ]; then
  say "the rerun did not pass (jobs $JOBIDS; chain end: $(cat $D/chain960c.one.end 2>/dev/null)); nothing pushed"
  tail -3 $D/finish960.judge | cut -c1-600; cat $D/chain960c.results
  $T note "t960: the 12-shape rerun on b8c2bb48649 (blx04 jobs $JOBIDS) did not pass: $(tail -1 $D/finish960.judge | cut -c1-300); nothing pushed"
  exit 3
fi
say "the rerun passed (jobs $JOBIDS)"
$T note "t960: the 12-shape rerun passed on the rebased head b8c2bb48649 (blx04 jobs $JOBIDS): 24 of 24 cells, 0 programs and 0 traces added on served requests; pushing both commits"

# 2. ltx-rt under the commits (coordinator rule, 05:00 PST 11-28)
cd $W || exit 5
[ "$(git rev-parse HEAD)" = $C2 ] || { say "the worktree head is not $C2"; exit 5; }
for t in 1 2 3; do git fetch -q origin ltx-rt && break; sleep 20; done
TIP=$(git rev-parse origin/ltx-rt); BASE=$(git rev-parse $C1^); MOVED=
if [ $TIP != $BASE ]; then
  say "ltx-rt moved under the commits: $(git log --format='%h %s' $BASE..$TIP | cut -c1-110 | paste -sd';' -)"
  [ -z "$(git log --format=%s $BASE..$TIP | grep -v '^minimax_h3: ')" ] || { say "a landing under them is not a minimax_h3 change"; exit 5; }
  [ -z "$(git diff --name-only $BASE $TIP | grep -v '\.py$')" ] || { say "a landing under them is not Python only"; exit 5; }
  python3 -I $D/bodies960.py $BASE $TIP || { say "a landing under them edits a function these commits edit: the 12-shape job reruns"; exit 5; }
  X=$(mktemp -d /tmp/t960-rb.XXXXXX)
  git worktree add -q --detach $X/w $TIP && git -C $X/w cherry-pick $C1 $C2 > $X/pick.log 2>&1 || { say "the commits do not rebase clean on $TIP"; tail -5 $X/pick.log; exit 5; }
  bash $D/hosttest960.sh $X/w $TEST > $X/test.log 2>&1 || { say "host tests fail on the rebased head"; tail -5 $X/test.log; exit 5; }
  say "rebased clean on ${TIP:0:11}, host tests pass: $(tail -1 $X/test.log)"
  git worktree remove --force $X/w
  MOVED="; ltx-rt then moved to ${TIP:0:11} under them: the functions these commits edit are unchanged, they rebase clean and their host tests pass there"
fi

# 3. checks on the stacked head, then one push
# the lean-code verdict of the exact head is written into the run folder by the skill, in the run that launched this
n=0; until grep -q "${C2:0:12}" $TTP_RUN_DIR/ponytail.json 2>/dev/null; do n=$((n + 1)); [ $n -le 60 ] || { say "no lean-code verdict for $C2 in the run folder"; exit 4; }; sleep 30; done
if [ -n "$MOVED" ] || ! grep -q "passed on ${C2:0:12}" $TTP_RUN_DIR/checks.out 2>/dev/null || [ "$(cat $TTP_RUN_DIR/checks.rc 2>/dev/null)" != 0 ]; then
  for t in 1 2 3 4 5 6; do $T checks --target origin/ltx-rt > $D/finish960.checks 2>&1; cr=$?; [ $cr = 75 ] || break; sleep 60; done
  [ $cr = 0 ] || { say "ttp checks failed on $C2 (rc=$cr)"; tail -5 $D/finish960.checks | cut -c1-300; exit 4; }
fi
out=$($T push --detach 2>&1); echo "$out"
marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
if [ -z "$marker" ] && echo "$out" | grep -q -- '--land'; then
  out=$($T push --detach --land 2>&1); echo "$out"; marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
fi
[ -n "$marker" ] || { say "no push marker"; exit 4; }
echo "$marker" > $D/finish960.marker
while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || { say "the push ended without landing (rc=$r)"; exit 4; }

# 4. the notes, the minute it is there
JOBS="jobs $JOBIDS on head ${C2:0:11} (both commits, on ${BASE:0:11})$MOVED; job 081 on 61f60ce8cfd ended on a fault of the test driver before any clip (no product fault); before the rebases jobs 068 (12 shapes) and 077 (default, t2va pipeline) on head 3480d64c258, on 372c0cd84cd"
{ grep -v '^cells:' $D/finish960.judge; cat $D/numbers960-static.txt; } > $D/finish960.numbers
NOPUSH=1 bash $D/land960.sh mystic "$JOBS"; m=$?
NOPUSH=1 bash $D/land960.sh default10 "$JOBS" $D/finish960.numbers; d=$?
$T obligation progress o177 "ltx-rt runs the Sol preset (3 dense steps, tau 1.13, sinks) for Mystic at 4 and 8 steps: $(cut -c1-12 $D/land960-mystic.sha 2>/dev/null) and $(cut -c1-12 $D/land960-default10.sha 2>/dev/null); blx04 $JOBIDS; sulphur told"
say "notes: mystic rc=$m default10 rc=$d"
[ $m = 0 ] && [ $d = 0 ]
