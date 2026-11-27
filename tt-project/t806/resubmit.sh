#!/bin/bash
# t806: the one resubmit of FF up's zone profile (zones-profile.patch with 8 sum slots), run model-free by chain806.sh
# once the exabox tunnel answers. Safe to run twice: a second call sees the recorded run and submits nothing.
#   resubmit.sh      exit 0 = the run is queued (its name is in $O/run.txt)
#                    exit 1 = nothing was queued and nothing is left behind: call again later (tunnel down, lock busy)
#                    exit 3 = needs a look before any new submit (the message says what)
R=/home/smarton/fasth3/tt-metal; W=$R/tt-project/worktrees/t806; P=$R/tt-project/t806/zones-profile.patch
O=/home/smarton/fasth3/data/t806; T=$R/tt-project/harness/bin/ttp
mkdir -p $O; cd $R || exit 3
if [ -s $O/run.txt ]; then echo "[t806] already submitted: $(cat $O/run.txt)"; exit 0; fi
if [ -e $O/submit.started ]; then
  echo "[t806] an earlier submit started ($(cat $O/submit.started)) and recorded no run: read $O/submit.log before any new submit"; exit 3
fi
timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=8 exabox-login true || { echo "[t806] the exabox tunnel does not answer"; exit 1; }
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { echo "[t806] worktree $W is not clean: no submit"; exit 3; }
git -C $W apply --check $P || { echo "[t806] the profile patch does not apply: no submit"; exit 3; }
git -C $W apply $P || exit 3
trap 'git -C $W apply -R $P || echo "[t806] the profile patch is still applied in $W"' EXIT
date -u '+%F %T UTC' > $O/submit.started
# One device job sized to the batch (three items of about 70 s each, the first with a cold kernel cache): 15 min, no repeat.
# --wait-node: if no candidate node takes a job at all, the run's own driver on the cluster tries again for up to 2 h.
timeout 560 $T lock --task 806 --timeout 150 exabox -- env FH_LOCKED=1 tt-project/exabox/submit.sh $W tt-project/t806/exa-ops.sh \
  --with tt-project/t791/test_t791_ops.py --with tt-project/t791/prof791.py \
  --env T791_ITEMS=profile:ff1:9216,profile:ff1:9216:4+3+16+2+2+1:lofi,profile:ff1:6112 --env T791_COUNTERS=0 --env T791_ITEM_S=240 \
  --node auto --wait-node 120 --time 15 --repeat 1 --name exa-ff1z-t806 \
  --purpose "t806: FF up zone profile with the math thread's commits, block init and start-up zoned (8 sum slots), 10 s, 10 s LoFi, 6 s" \
  > $O/submit.log 2>&1
rc=$?
run=$(sed -n 's/^run=//p' $O/submit.log | tail -1)
tail -n 12 $O/submit.log
if [ -z "$run" ]; then
  # Nothing reached the cluster's queue in these cases, so the next call may submit: 75 = the exabox lock is busy,
  # 255 = the wrapper found the alias down before changing anything, 5 = the wrapper stopped in a sync or transfer.
  case $rc in
    75|255|5) rm -f $O/submit.started; echo "[t806] submit rc=$rc and no run: nothing queued, try again later"; exit 1;;
  esac
  # 2 = the device lint refused the job script; anything else (124 = cut by the timeout) may have started the run's driver.
  echo "[t806] submit rc=$rc and no run: look at $O/submit.log before any new submit"; exit 3
fi
echo "$run" > $O/run.txt
$T note "t806: FF up zone profile resubmitted as exabox run $run (8 sum slots; one device job of 15 min, no repeat)" > /dev/null 2>&1
echo "[t806] queued: $run"
exit 0
