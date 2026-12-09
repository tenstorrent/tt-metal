#!/bin/bash
# chain1638.sh (TASK 1638 COPY of t1623/chain1623c.sh, names changed) <name> <label> <inside> [<force NN:file>|-] [<max jobs, default 2>]:
# the per-op dump of the attention half with the fp32 arm on, on blx04 through its broker (run1638.sh, ltx-rt head
# 632e733c6260 on the shared build f1d42f712847; forward 0 of the 4 s Flash request). One broker job; a second only when
# the first was stopped by the clock or a preempt (exit 7). blx04 by the coordinator's update of 06:03 EST 12-09.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1638/chain1638.sh <name> <label> <inside>
set -o pipefail
N=${1:?name}; LABEL=${2:?label}; INSIDE=${3:?inside}; FORCE=${4:--}; MAX=${5:-2}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1638; Q=/home/smarton/fasth3/data/t1638
SHA=632e733c626087492d717b6d6af0542bfe0d98a1
# blx04 reason (the coordinator's line, update of 06:03 EST 12-09):
export FASTH3_BLX04_REASON="the per-op dump's driver, env and inputs (task 1623) are on blx04; both READY lanes were queued at 05:59 EST (yyz2-c21u08 behind another project's checks with 3 waiters, yyz2-d30u08 with FastH3 jobs), f201's device was held by its broker, f202 and f302 by the serving project sulphur, yyz2-d26u08 is out."
source "${CHAINLIB:-$P/harness/templates/chain/chainlib.sh}"
CHAIN_STATE=$Q/$N.state; CHAIN_LOG=$Q/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=40; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=1
now() { TZ=America/Toronto date '+%H:%M %Z'; }
say() { echo "$(now) $*" | tee -a $Q/$N.log; }
mkdir -p $Q/dev $Q/tmp
spec=$Q/spec-$N.txt
# The broker time limit is 600, the cap (this job's device time is not measured); run1638.sh gets 50 s less as its budget.
TMO=600
printf 'ID=flash-t1638-%s\nTASK=t1638\nCONFIG=flash-t1638-%s\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1638.sh %s %s %s %s %s\n' \
  $N $LABEL $TMO $Q $P/t636/env636.yaml $D $SHA $LABEL $((TMO - 50)) "$INSIDE" "$FORCE" > $spec.tmp && mv $spec.tmp $spec
FAIL=1
for k in $(seq 1 $MAX); do
  bash $D/run1638.sh $SHA $LABEL check "$INSIDE" "$FORCE" >> $Q/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $Q/$N.log)"; FAIL=13; break; }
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
