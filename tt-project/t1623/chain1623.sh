#!/bin/bash
# chain1623.sh <name> <plan> [<max jobs, default 2>] [<after>]: the camera-hold check job (run1623.sh), resubmitted once on exit 7
# One blx04 broker job (600 s, preemptable): HyperFlow Flash 10 s 1344x768 first-picture ex4 clips of the plan, as arm O
# (flasho10) and as the fp32 attention arm (flashofp10), each arm its own process, on ltx-rt head 632e733c6260 with the shared build
# f1d42f712847. A second job only when the first was stopped by the clock or a preempt (exit 7: kept clips are not redone).
# <after>: rc file of an earlier chain of this task; nothing is submitted before it exists.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1623/chain1623.sh <name> <plan> [<max>] [<after>]
set -o pipefail
N=${1:?name}; PLAN=${2:?plan}; MAX=${3:-2}; AFTER=${4:-}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1623; Q=/home/smarton/fasth3/data/t1623
SHA=632e733c626087492d717b6d6af0542bfe0d98a1
source "${CHAINLIB:-$P/harness/templates/chain/chainlib.sh}"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=40; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=1
now() { TZ=America/Toronto date '+%H:%M %Z'; }
say() { echo "$(now) $*" | tee -a $D/$N.log; }
mkdir -p $Q/clips
spec=$D/spec-$N.txt
# The broker time limit is 600, the cap (this job's device time is not measured); run1623.sh gets 50 s less as its budget.
TMO=600
printf 'ID=flash-t1623-%s\nTASK=t1623\nCONFIG=flash-t1623-%s\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1623.sh %s %s %s\n' \
  $N camera-fp32 $TMO $Q $P/t636/env636.yaml $D $SHA $((TMO - 50)) "$PLAN" > $spec.tmp && mv $spec.tmp $spec
# <after>: the rc file of an earlier chain of this task; this chain submits only once that file exists
if [ -n "$AFTER" ]; then say "$N: waits for $AFTER"; while [ ! -e "$AFTER" ]; do sleep 30; done; say "$N: $AFTER holds $(cat $AFTER)"; fi
FAIL=1
for k in $(seq 1 $MAX); do
  bash $D/run1623.sh $SHA check "$PLAN" >> $D/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; rc=0
  chain_job $N.$k $D/blx04-submit.sh $spec < /dev/null || rc=$?
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job (rc=$rc): every submit was refused or the broker lost it"; FAIL=12; break; }
  say "$N.$k blx04 job $CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} exit ${CHAIN_JOB_EXIT:--}"
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    say "device fault lines in job $CHAIN_JOB_ID's log: stopped, no retry"; FAIL=99; break; fi
  if [ "$CHAIN_JOB_EXIT" = 0 ]; then FAIL=0; break; fi
  [ "$CHAIN_JOB_EXIT" = 7 ] || { FAIL=6; break; }  # only a stop by the clock or a preempt is resumed
done
say "$N: chain ends with $FAIL"
exit $FAIL
