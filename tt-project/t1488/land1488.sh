#!/bin/bash
# t1488: start the landing step of the next Flash table-floor cell on ltx-rt (ttp push only: it rebases onto the tip
# and runs the checks itself). Run by a worker run of task 1488 (ttp push and ttp checks need $TTP_RUN_DIR), never as
# an on_pass_cmd. Safe to run twice. Stage 10s until after1488.sh recorded its landing ($S/landed-10s.sha), then 15s:
# each cell lands alone. Every exit 0 names the hand-off file to copy to $TTP_RUN_DIR/result.json.
# Exit 0: a push or a checks run of this stage is started or already running.
# 1: not yet (the Flash port is not on origin/ltx-rt). 2: the land worktree is not clean.
# 3: a standard-tier run must judge: product code under the land head differs from the device-tested head (one 600 s
#    preemptable blx04 job on that head first, never 1200), a pick that does not apply, failed checks, over 400 lines.
# 5: ttp push or ttp checks refused. 6: no $TTP_RUN_DIR. 7: both cells are landed. 75: GitHub does not answer.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t1488; S=/home/smarton/fasth3/data/t1488/land
WT=$P/tt-project/worktrees/t1488-land; TTP=$P/tt-project/harness/bin/ttp
FLASH=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py
PROD=(. ':(exclude)tt-project' ':(exclude,glob)**/tests/**' ':(exclude,glob)**/test_*.py' ':(exclude,glob)**/*.md'
      ':(exclude)scratch' ':(exclude)tmp')
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run of task 1488"; exit 6; }
mkdir -p $S
[ -s $S/landed-15s.sha ] && { echo "both cells are landed: nothing to push"; exit 7; }
if [ -s $S/landed-10s.sha ]; then
  st=15s; N=1; B=ttp/t1488-flash-dense-matmul-block-table-floor-on--land15
  REV=c6ef2107d5318f950443efafdc0553c8b9e2fefa; TEST=59c3debd2a7dbb6e6e3137a5be85a105c220bf7e
  # VBench (run 5616): imaging_quality of this cell is a MISS by RULE-port-add3-1488.txt (-0.00084 against a dense
  # spread of 0.00077). It lands only on the coordinator's word; the run that reads that word touches the file.
  [ -e $S/vb15.go ] || { echo "the 15 s cell waits on the coordinator's word on its VBench imaging_quality miss" \
                              "(-0.00084 against a dense spread of 0.00077): once the spec carries it, touch $S/vb15.go"; exit 3; }
else
  st=10s; N=5; B=ttp/t1488-flash-dense-matmul-block-table-floor-on--land
  REV=ef3e3b2b214ce498bc0e30a6fbd1a1d31adfd483; TEST=bd5a77207f8c1aa422ae811775745e3a4fe2307e
fi
# chain1488e.sh's gate: the land head whose own blx04 job was byte-identical with the first tested head's clips.
[ -s $S/tested-$st.sha ] && TEST=$(cat $S/tested-$st.sha)
M=$S/push-$st.marker
handoff_device() {   # the land head's own blx04 job (chain1488e.sh) has no verdict yet: a light wait on it
  ST=$st HEAD=$(git -C $WT rev-parse HEAD) OUT=$S/handoff-$st-device.json python3 - <<'PY'
import json, os
st, head, out = (os.environ[k] for k in ("ST", "HEAD", "OUT"))
d = "/home/smarton/fasth3/tt-metal/tt-project/t1488"
r = {"status": "waiting", "wake_tier": "light", "retry_after_s": 600,
     "waiting_for": f"the 600 s blx04 job on the Flash {st} land head {head[:12]} (chain1488e, through the blx04 broker)",
     "retry_when": f"bash {d}/probe1488e.sh {st}",
     "next_step": (f"Run `bash {d}/land1488.sh` again: with the land head's clips byte-identical with the first tested "
                   "head's it starts the push (exit 0: copy the hand-off file it names to $TTP_RUN_DIR/result.json; "
                   "3: a standard-tier run reads what it printed)."),
     "summary": (f"Product code under the Flash {st} land head {head[:12]} differs from the first device-tested head "
                 "(other landings went in under my commits), so the spec's one 600 s preemptable blx04 job on the "
                 "land head runs first. Nothing of this cell is landed yet."),
     "message": (f"The Flash {st} first + last cell waits on one 600 s blx04 job on its exact land head {head[:12]}; "
                 "the push to ltx-rt starts when its clips match the tested ones byte for byte. Not landed yet."),
     "self_check": "land1488.sh checked the land worktree, the Flash port on origin/ltx-rt and product code first."}
json.dump(r, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
PY
  echo "hand-off: cp $S/handoff-$st-device.json \$TTP_RUN_DIR/result.json"
}
handoff() {   # $1: push | checks; writes $S/handoff-$st-$1.json
  ST=$st KIND=$1 HEAD=$(git -C $WT rev-parse HEAD) RUN=$TTP_RUN_DIR OUT=$S/handoff-$st-$1.json python3 - <<'PY'
import json, os
st, kind, head, run, out = (os.environ[k] for k in ("ST", "KIND", "HEAD", "RUN", "OUT"))
d = "/home/smarton/fasth3/tt-metal/tt-project/t1488"
land = f"bash {d}/land1488.sh"
codes = ("exit 0: copy the hand-off file it names to $TTP_RUN_DIR/result.json; 1 or 75: hand off waiting on "
         f"`bash {d}/wake1488.sh`, wake_tier light; 2, 3 or 5: hand off waiting with wake_tier standard and "
         "retry_after_s 0, quoting its last lines; 7: both cells are landed, hand off done")
if kind == "push":
    r = {"status": "waiting", "wake_tier": "light", "retry_after_s": 600,
         "waiting_for": f"the detached ttp push of the Flash {st} first + last cell (land head {head[:12]}) to ltx-rt",
         "retry_when": f"bash {d}/push-probe1488.sh", "on_pass_cmd": f"bash {d}/after1488.sh",
         "next_step": (f"The on_pass_cmd posts the landed note and the note to sulphur. Woken by its exit 10 (the 10 s "
                       f"cell is landed and told): run `{land}` for the 15 s cell ({codes}). Woken by its exit 3 or 4: "
                       "hand off waiting with wake_tier standard and retry_after_s 0, quoting its last lines."),
         "summary": (f"The push of the Flash {st} first + last table-floor cell (land head {head[:12]}) to ltx-rt is "
                     "started with ttp push --detach; it rebases onto the tip and runs the checks itself. Nothing is "
                     "landed yet. The landed note and the note to sulphur go out from the on_pass_cmd once it lands."),
         "message": (f"The Flash {st} first + last cell is being pushed to ltx-rt now (land head {head[:12]}; the "
                     "push runs the checks first). Nothing is landed yet; the landed note and the note to sulphur "
                     "follow when it is on."),
         "self_check": ("land1488.sh checked before the push: the land worktree clean, the Flash port on "
                        "origin/ltx-rt, product code under the land head equal to the device-tested head, 400 added "
                        "lines or fewer.")}
else:
    r = {"status": "waiting", "retry_after_s": 600,
         "waiting_for": f"ttp checks on the Flash {st} land head {head[:12]} (plain ttp push needs its pass)",
         "retry_when": f"/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp checks --result {run}",
         "next_step": f"Run `{land}` again: with the checks passed it starts the push ({codes}).",
         "summary": (f"ttp checks is started detached on the Flash {st} land head {head[:12]}: plain ttp push lands "
                     "only a head the checks passed in this worktree. Nothing is landed yet."),
         "message": (f"The checks are running on the Flash {st} first + last land head {head[:12]}; the push to "
                     "ltx-rt starts when they pass. Nothing of this cell is landed yet."),
         "self_check": "land1488.sh checked the land worktree, the Flash port on origin/ltx-rt and product code first."}
json.dump(r, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
PY
  echo "hand-off: cp $S/handoff-$st-$1.json \$TTP_RUN_DIR/result.json"
}
cd $WT || exit 2
if [ -s $M ]; then
  $TTP push --result "$(cat $M)" --pushed >/dev/null 2>&1; rc=$?
  if [ $rc = 0 ] || [ $rc = 1 ]; then echo "a push of the $st cell is already recorded (probe rc $rc)"; handoff push; exit 0; fi
  echo "the recorded push of the $st cell ended without landing (probe rc $rc): its log needs a read"; exit 3
fi
if [ -s $S/checks-$st.run ]; then
  CR=$(cat $S/checks-$st.run)
  $TTP checks --result "$CR" >/dev/null 2>&1; rc=$?
  [ $rc = 1 ] && { echo "the checks of the $st land head still run ($CR)"; TTP_RUN_DIR=$CR handoff checks; exit 0; }
fi
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the land worktree has uncommitted changes"; exit 2; }
timeout 90 git fetch -q origin ltx-rt || { echo "GitHub does not answer from blx04 (git fetch origin ltx-rt)"; exit 75; }
TIP=$(git rev-parse origin/ltx-rt) || exit 3
git cat-file -e $TIP:$FLASH 2>/dev/null || { echo "the Flash port is not on origin/ltx-rt (${TIP:0:12})"; exit 1; }
if [ $st = 15s ]; then
  git merge-base --is-ancestor "$(cat $S/landed-10s.sha)" $TIP \
      || { echo "the landed 10 s commit $(cat $S/landed-10s.sha) is not on origin/ltx-rt (${TIP:0:12})"; exit 3; }
fi
# The land head: the reviewed head while its base is on ltx-rt (ttp push rebases it), else my commits picked onto the tip.
BASE=$(git rev-parse $REV~$N) || exit 3
pid_() { git diff "$1" "$2" | git patch-id --stable | cut -d' ' -f1; }
if git merge-base --is-ancestor $BASE $TIP; then
  [ "$(git rev-parse HEAD)" = $REV ] || git checkout -q -B $B $REV || exit 2
  FROM=$BASE
elif [ "$(git rev-parse -q --verify $B~$N)" = $TIP ] && [ "$(pid_ $TIP $B)" = "$(pid_ $BASE $REV)" ]; then
  [ "$(git rev-parse HEAD)" = "$(git rev-parse $B)" ] || git checkout -q $B || exit 2
  FROM=$TIP
else
  git checkout -q -B $B $TIP || exit 2
  if ! SKIP=check-models-do-not-import-tests git cherry-pick $(git rev-list --reverse $BASE..$REV) > $S/pick-$st.log 2>&1; then
    git cherry-pick --abort 2>/dev/null; git checkout -q -B $B $REV
    echo "my $N commits do not pick onto origin/ltx-rt ${TIP:0:12} (log: $S/pick-$st.log)"; exit 3
  fi
  FROM=$TIP
fi
H=$(git rev-parse HEAD)
[ "$(git rev-list --count $FROM..$H)" = $N ] || { echo "the land head $H does not hold exactly my $N commits over ${FROM:0:12}"; exit 3; }
# What lands is my commits on the tip: its product code equals the device-tested head's only if the head's does and
# nothing under it changed between the head's base and the tip.
if ! git diff --quiet $TEST $H -- "${PROD[@]}" || ! git diff --quiet $FROM $TIP -- "${PROD[@]}"; then
  echo "product code under the $st land head differs from the device-tested head ${TEST:0:12} (tip ${TIP:0:12}):"
  { git diff --stat $TEST $H -- "${PROD[@]}"; git diff --stat $FROM $TIP -- "${PROD[@]}"; } | tail -8
  if [ -s $S/tested-$st.diff ]; then echo "the land head's own blx04 job did not carry over:"; cut -c1-400 $S/tested-$st.diff; exit 3; fi
  if [ ! -s $S/tested-$st.sha ] && ! bash $D/probe1488e.sh $st > /dev/null 2>&1; then
    echo "the 600 s blx04 job on the $st land head (chain1488e) has no verdict yet"; handoff_device; exit 0
  fi
  echo "one 600 s preemptable blx04 job on my commits over the tip before the push, never 1200"; exit 3
fi
added=$(git diff --numstat $FROM $H -- . ':(exclude)tt-project' ':(exclude,glob)**/*.md' | awk '{s += $1} END {print s + 0}')
[ "$added" -le 400 ] || { echo "$added added lines, over 400"; exit 3; }
[ -e "$TTP_RUN_DIR/ponytail.json" ] || [ ! -e $D/ponytail-${H:0:12}.json ] || cp $D/ponytail-${H:0:12}.json "$TTP_RUN_DIR/ponytail.json"
out=$($TTP push --detach 2>&1); rc=$?
echo "$out" | tail -12
m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
if [ $rc = 0 ] && [ -n "$m" ]; then
  echo "$m" > $M.new && mv $M.new $M; echo $H > $S/head-$st.sha
  echo "pushing the $st cell $H"; handoff push; exit 0
fi
if echo "$out" | grep -q "ttp checks. has not passed"; then
  if [ "$(cat $S/checks-$st.head 2>/dev/null)" = $H ]; then
    echo "ttp checks already ran on $H ($(cat $S/checks-$st.run)) and the push still asks for its pass: read its log"; exit 3
  fi
  $TTP checks --target origin/ltx-rt --detach --worktree $WT 2>&1 | tail -4; rc=$?
  [ $rc = 0 ] || { echo "ttp checks --detach rc $rc"; exit 5; }
  echo "$TTP_RUN_DIR" > $S/checks-$st.run; echo $H > $S/checks-$st.head
  echo "checks started on the $st land head $H"; handoff checks; exit 0
fi
echo "ttp push --detach rc $rc, no marker"; exit 5
