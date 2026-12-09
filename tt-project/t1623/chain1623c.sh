#!/bin/bash
# chain1623b.sh (TASK 1608 COPY of t1577/chain1577.sh, names changed) <name> <label> <inside> [<force NN:file>|-] [<max jobs, default 2>]: task 1577's per-block dump job on
# blx04 (run1623c.sh, ltx-rt head 632e733c6260 on the shared build f1d42f712847; forward 0 of the 4 s Flash request, every
# block's output kept). One broker job; a second only when the first was stopped by the clock or a preempt (exit 7:
# the driver resumes into the same folder). From harness/templates/chain/example-chain.sh and t1517/chain1517.sh.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1608/chain1623b.sh <name> <label> <inside>
set -o pipefail
N=${1:?name}; LABEL=${2:?label}; INSIDE=${3:?inside}; FORCE=${4:--}; MAX=${5:-2}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1623; Q=/home/smarton/fasth3/data/t1623
SHA=632e733c626087492d717b6d6af0542bfe0d98a1
source "${CHAINLIB:-$P/harness/templates/chain/chainlib.sh}"
CHAIN_STATE=$Q/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=40; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=1
now() { TZ=America/Toronto date '+%H:%M %Z'; }
say() { echo "$(now) $*" | tee -a $D/$N.log; }
mkdir -p $Q/dev $Q/tmp
spec=$D/spec-$N.txt
# The broker time limit is 600, the cap (this job's device time is not measured); run1623c.sh gets 50 s less as its budget.
TMO=600
printf 'ID=flash-t1623-%s\nTASK=t1623\nCONFIG=flash-t1623-%s\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1623c.sh %s %s %s %s %s\n' \
  $N $LABEL $TMO $Q $P/t636/env636.yaml $D $SHA $LABEL $((TMO - 50)) "$INSIDE" "$FORCE" > $spec.tmp && mv $spec.tmp $spec
FAIL=1
for k in $(seq 1 $MAX); do
  bash $D/run1623c.sh $SHA $LABEL check "$INSIDE" "$FORCE" >> $D/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; break; }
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
