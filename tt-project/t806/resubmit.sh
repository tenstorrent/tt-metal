#!/bin/bash
# t806: the one resubmit of FF up's zone profile (zones-profile.patch with 8 sum slots), run model-free by chain806.sh.
# Safe to run twice: a second call sees the recorded run and submits nothing.
# Exabox ssh goes only over the project's shared connection (msg #1120, harness/bin/fasth3-exabox-conn): this script
# opens none itself and submits only once tt-project/exabox/submit.sh uses that connection too (task #818).
#   resubmit.sh      exit 0 = the run is queued (its name is in $O/run.txt)
#                    exit 1 = nothing queued, nothing left behind: call again later (shared connection down, wrapper
#                             not on it yet, exabox lock busy)
#                    exit 2 = the wrapper stopped before it queued anything (connection lost, sync or transfer
#                             failed): call again, a few times at most
#                    exit 3 = needs a look before any new submit (the message says what)
R=/home/smarton/fasth3/tt-metal; W=$R/tt-project/worktrees/t806; P=$R/tt-project/t806/zones-profile.patch
O=/home/smarton/fasth3/data/t806; T=$R/tt-project/harness/bin/ttp; C=$R/tt-project/harness/bin/fasth3-exabox-conn
mkdir -p $O; cd $R || exit 3
if [ -s $O/run.txt ]; then echo "[t806] already submitted: $(cat $O/run.txt)"; exit 0; fi
if [ -e $O/submit.started ]; then
  echo "[t806] an earlier submit started ($(cat $O/submit.started)) and recorded no run: read $O/submit.log before any new submit"; exit 3
fi
if [ -z "${T806_LOCKED:-}" ]; then
  $C up || { echo "[t806] the shared exabox connection is down"; exit 1; }
  grep -q exabox-conn tt-project/exabox/submit.sh || { echo "[t806] tt-project/exabox/submit.sh does not use the shared connection yet"; exit 1; }
  # The patch goes in and the submit runs only while the exabox lock is held; a busy lock leaves nothing behind.
  $T lock --task 806 --timeout 900 exabox -- env FH_LOCKED=1 T806_LOCKED=1 bash $R/tt-project/t806/resubmit.sh; rc=$?
  [ $rc != 75 ] || { echo "[t806] the exabox lock stayed busy: nothing queued"; exit 1; }
  exit $rc
fi
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { echo "[t806] worktree $W is not clean: no submit"; exit 3; }
git -C $W apply --check $P || { echo "[t806] the profile patch does not apply: no submit"; exit 3; }
git -C $W apply $P || exit 3
trap 'git -C $W apply -R $P || echo "[t806] the profile patch is still applied in $W"' EXIT
date -u '+%F %T UTC' > $O/submit.started
# One device job sized to the batch (three items of about 70 s each, the first with a cold kernel cache): 15 min, no repeat.
# --wait-node: if the node takes no job at all, the run's own driver on the cluster tries again for up to 2 h.
# The node is named, not auto: auto takes an idle candidate first, and the idle one, bh-glx-120-a07u08, has had 8 of its
# 32 chips reading 0xffffffff since 06:34 PST 11-27 (job 241402 died on it at device open). The job queues behind the
# other user's job on the named node (plain sbatch, no preempt).
timeout 480 tt-project/exabox/submit.sh $W tt-project/t806/exa-ops.sh \
  --with tt-project/t791/test_t791_ops.py --with tt-project/t791/prof791.py \
  --env T791_ITEMS=profile:ff1:9216,profile:ff1:9216:4+3+16+2+2+1:lofi,profile:ff1:6112 --env T791_COUNTERS=0 --env T791_ITEM_S=240 \
  --node ${T806_NODE:-bh-glx-120-a06u08} --wait-node 120 --time 15 --repeat 1 --name exa-ff1z-t806 \
  --purpose "t806: FF up zone profile with the math thread's commits, block init and start-up zoned (8 sum slots), 10 s, 10 s LoFi, 6 s" \
  > $O/submit.log 2>&1
rc=$?
run=$(sed -n 's/^run=//p' $O/submit.log | tail -n 1)
tail -n 12 $O/submit.log
if [ -z "$run" ]; then
  # 255 = the wrapper found the connection down before it changed anything, 5 = it stopped in a sync or transfer:
  # nothing reached the cluster's queue, so a later call may submit.
  case $rc in
    255|5) rm -f $O/submit.started; echo "[t806] submit rc=$rc and no run: nothing queued"; exit 2;;
  esac
  # 2 = the device lint refused the job script; anything else (124 = cut by the timeout) may have started the run's driver.
  echo "[t806] submit rc=$rc and no run: look at $O/submit.log before any new submit"; exit 3
fi
echo "$run" > $O/run.txt
$T note "t806: FF up zone profile resubmitted as exabox run $run (8 sum slots; one device job of 15 min, no repeat)" > /dev/null 2>&1
echo "[t806] queued: $run"
exit 0
