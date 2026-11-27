#!/bin/bash
# t806: the one resubmit of FF up's zone profile (zones-profile.patch with 8 sum slots), run model-free by the wait's
# on_pass_cmd once the exabox tunnel answers. Safe to run twice: a second call sees the recorded run and submits nothing.
#   resubmit.sh      exit 0 = the run is queued (its name is in $O/run.txt); anything else wakes the task
R=/home/smarton/fasth3/tt-metal; W=$R/tt-project/worktrees/t806; P=$R/tt-project/t806/zones-profile.patch
O=/home/smarton/fasth3/data/t806; T=$R/tt-project/harness/bin/ttp
mkdir -p $O; cd $R || exit 1
if [ -s $O/run.txt ]; then echo "[t806] already submitted: $(cat $O/run.txt)"; exit 0; fi
if [ -e $O/submit.started ]; then
  echo "[t806] an earlier submit started ($(cat $O/submit.started)) and recorded no run: read $O/submit.log before any new submit"; exit 1
fi
timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=8 exabox-login true || { echo "[t806] the exabox tunnel does not answer"; exit 1; }
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { echo "[t806] worktree $W is not clean: no submit"; exit 1; }
git -C $W apply --check $P || { echo "[t806] the profile patch does not apply: no submit"; exit 1; }
git -C $W apply $P || exit 1
trap 'git -C $W apply -R $P || echo "[t806] the profile patch is still applied in $W"' EXIT
date -u '+%F %T UTC' > $O/submit.started
# One device job sized to the batch (three items of about 70 s each, the first with a cold kernel cache): 15 min, no repeat.
timeout 560 $T lock --task 806 --timeout 150 exabox -- env FH_LOCKED=1 tt-project/exabox/submit.sh $W tt-project/t806/exa-ops.sh \
  --with tt-project/t791/test_t791_ops.py --with tt-project/t791/prof791.py \
  --env T791_ITEMS=profile:ff1:9216,profile:ff1:9216:4+3+16+2+2+1:lofi,profile:ff1:6112 --env T791_COUNTERS=0 --env T791_ITEM_S=240 \
  --node auto --time 15 --repeat 1 --name exa-ff1z-t806 \
  --purpose "t806: FF up zone profile with the math thread's commits, block init and start-up zoned (8 sum slots), 10 s, 10 s LoFi, 6 s" \
  > $O/submit.log 2>&1
rc=$?
run=$(sed -n 's/^run=//p' $O/submit.log | tail -1)
tail -n 12 $O/submit.log
if [ -z "$run" ]; then
  # A busy lock (75) changed nothing: the next call may submit. Anything else stays marked for a look.
  [ $rc = 75 ] && rm -f $O/submit.started
  echo "[t806] submit rc=$rc and no run"; exit 1
fi
echo "$run" > $O/run.txt
$T note "t806: FF up zone profile resubmitted as exabox run $run (8 sum slots; one device job of 15 min, no repeat)" > /dev/null 2>&1
echo "[t806] queued: $run"
exit 0
