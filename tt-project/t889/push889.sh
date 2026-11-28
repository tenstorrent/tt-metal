#!/bin/bash
# t889: publish the e2e-checked landing head (two commits: main's #66705, then the row-max cut) on ltx-rt, fast-forward only (from
# t856/push856.sh). Run by a worker run after chain889 ended 0, not as an on_pass_cmd (the push gate reads the
# ponytail lane verdict from $TTP_RUN_DIR; this copies the lane's file, unedited, there). Safe to run twice.
# Exit 0: push started (marker in push.marker) or ltx-rt already has the head. 2: worktree not clean.
# 3: ltx-rt moved in the change's files (rebase, new e2e). 4: no e2e pass for the head. 5: ttp push refused or no marker. 6: no $TTP_RUN_DIR.
# 7: the dense steady step is over 1.05 x job 927's 1725.5 ms (judge before pushing). 75: GitHub ssh fails.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t889; WT=$P/tt-project/worktrees/t889; TTP=$P/tt-project/harness/bin/ttp
cd $WT || exit 2
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run"; exit 6; }
H=$(git rev-parse HEAD); BASE=$(git rev-parse HEAD~2); O=/home/smarton/fasth3/data/t889/out_$(echo $H | cut -c1-11)
[ "$(cat $D/chain889.done 2>/dev/null)" = 0 ] && [ -e $O/complete ] || { echo "no e2e pass for $H: chain889.done='$(cat $D/chain889.done 2>/dev/null)', $O/complete $([ -e $O/complete ] && echo there || echo missing)"; exit 4; }
python3 -c "
import json, sys
m = json.load(open('$O/summary.json'))['default']['steady_step_ms_mean']
print('dense steady step', m, 'ms (job 927 on the commit below: 1725.5 ms)'); sys.exit(0 if m and m <= 1812 else 1)" || exit 7
rm -f $WT/models/tt_dit/tests/models/minimax_h3/test_t889_batch.py
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the worktree has uncommitted changes"; exit 2; }
[ -e "$TTP_RUN_DIR/ponytail.json" ] || cp $D/ponytail.json "$TTP_RUN_DIR/ponytail.json" || exit 6
if [ -s $D/push.marker ]; then
  $TTP push --result "$(cat $D/push.marker)" --pushed; rc=$?
  [ $rc = 0 ] || [ $rc = 1 ] && { echo "a push of this head is already recorded ($(cat $D/push.marker), probe rc $rc)"; exit 0; }
  echo "the recorded push ended without landing (probe rc $rc): starting another"
fi
timeout 120 git fetch origin ltx-rt 2>&1 | tail -2 || { echo "fetch failed: GitHub ssh"; exit 75; }
tip=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor $H $tip && { echo "already on ltx-rt: $tip contains $H"; echo "$tip" > $D/push.already; exit 0; }
# A move that touches none of the change's files keeps the e2e pass: ttp push rebases onto it.
[ "$tip" = $BASE ] || git diff --quiet $BASE $tip -- ttnn/cpp/ttnn/operations/transformer/sdpa tests/nightly/blackhole/sdpa \
  || { echo "ltx-rt moved to $tip in the change's files (the e2e ran on $BASE): rebase, and rerun the e2e on the new head"; exit 3; }
[ "$tip" = $BASE ] || echo "ltx-rt moved to $tip outside the change's files: the e2e pass stands, ttp push rebases"
out=$($TTP push --detach 2>&1); rc=$?
echo "$out" | tail -8
m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
[ $rc = 0 ] && [ -n "$m" ] || { echo "ttp push --detach rc $rc, no marker"; exit 5; }
echo "$m" > $D/push.marker.new && mv $D/push.marker.new $D/push.marker
echo "pushing $H; probe: $TTP push --result $m"
