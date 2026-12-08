#!/bin/bash
# chain1517.sh <name> <label> <plan> [<max jobs, default 2>]: task 1517's arm O dump job on blx04 (run1517.sh, the port
# head 10155687b2b4 with every speed default off, per-forward rows kept). One broker job; a second only when the first
# was stopped by the clock or a preempt (exit 7: run1517.sh resumes the plan). From harness/templates/chain/example-chain.sh.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1517/chain1517.sh <name> <label> <plan>
set -o pipefail
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; MAX=${4:-2}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1517; R17=/home/smarton/fasth3/data/t1517
SHA=10155687b2b4344e0a38b5d90be9de33b0a08162
source "${CHAINLIB:-$P/harness/templates/chain/chainlib.sh}"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=40; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=1
now() { TZ=America/Toronto date '+%H:%M %Z'; }
say() { echo "$(now) $*" | tee -a $D/$N.log; }
mkdir -p $R17/out $R17/tmp
spec=$D/spec-$N.txt
# T1517_TIMEOUT: the broker time limit of a job (450 as job 141 ran; 600, the cap, for an arm whose device time is not
# measured yet); run1517.sh gets 50 s less as its own budget.
TMO=${T1517_TIMEOUT:-450}; case $TMO in 450|600) ;; *) echo "T1517_TIMEOUT is 450 or 600" >&2; exit 2 ;; esac
printf 'ID=flash-t1517-%s\nTASK=t1517\nCONFIG=flash-t1517-%s\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1517.sh %s %s %s %s -\n' \
  $N $LABEL $TMO $R17 $P/t636/env636.yaml $D $SHA $LABEL $((TMO - 50)) "$PLAN" > $spec.tmp && mv $spec.tmp $spec
FAIL=1
for k in $(seq 1 $MAX); do
  bash $D/run1517.sh $SHA $LABEL check "$PLAN" - >> $D/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $D/$N.log)"; FAIL=13; break; }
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
