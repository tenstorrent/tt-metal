#!/bin/bash
# chain1642.sh <name> <label> <plan> [<max jobs, default 4>]: the author's clips of the 15 s first-keyframe cell (runa1642.sh).
# One blx04 broker job at a time (600 s, preemptable): HyperFlow Flash as pshah/hyperflow-flash at 4bf18ea1f153 runs it,
# 15 s 1344x768 start-picture ex4 clips of the plan. A next job only when the one before was stopped by the clock or a
# preempt (exit 7: kept clips are not redone; each job loads the model again, about 245 s). From t1623/chain1623.sh.
# State, log and specs: /home/smarton/fasth3/data/t1642/chain (not in the repo). After a reboot start it again the
# same way: chain_job adopts the job on record.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" <name> -- bash tt-project/t1642/chain1642.sh <name> <label> <plan> [<max>]
set -o pipefail
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; MAX=${4:-4}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1642; Q=/home/smarton/fasth3/data/t1642; C=$Q/chain
SHA=4bf18ea1f1538661292cdb6167b1870b8fb50eb4
export FASTH3_BLX04_REASON=${FASTH3_BLX04_REASON:-"the author's branch tree copy, his converted Flash transformer leaf and the kernel cache of his jobs exist only on the project host; a lane would need several jobs only to convert the transformer."}
mkdir -p $C $Q/out || exit 3
source "${CHAINLIB:-$P/harness/templates/chain/chainlib.sh}"
CHAIN_STATE=$C/$N.state; CHAIN_LOG=$C/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=1
now() { TZ=America/Toronto date '+%H:%M %Z'; }
say() { echo "$(now) $*" | tee -a $C/$N.log; }
kept() { ls $Q/out/$LABEL/$LABEL-ex4s-*.json 2>/dev/null | grep -c . || true; }
spec=$C/spec-$N.txt
# The broker time limit is 600, the cap (this job's device time is not measured); runa1642.sh gets 570 s as its budget.
printf 'ID=flash-t1642-%s\nTASK=t1642\nCONFIG=flash-t1642-author\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/runa1642.sh %s %s 570 %s -\n' \
  $N $Q $P/t636/env636.yaml $D $SHA $LABEL "$PLAN" > $spec.tmp && mv $spec.tmp $spec
FAIL=1
for k in $(seq 1 $MAX); do
  bash $D/runa1642.sh $SHA $LABEL check "$PLAN" - >> $C/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $C/$N.log)"; FAIL=13; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; rc=0
  chain_job $N.$k $D/blx04-submit.sh $spec < /dev/null || rc=$?
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job (rc=$rc): every submit was refused or the broker lost it"; FAIL=12; break; }
  say "$N.$k blx04 job $CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} exit ${CHAIN_JOB_EXIT:--}, $(kept) clips kept, host load1 $(cut -d' ' -f1 /proc/loadavg)"
  ttp progress report result --key "$N.$k" "task 1642 author render: blx04 job $CHAIN_JOB_ID exit ${CHAIN_JOB_EXIT:--}, $(kept) of 3 clips kept in $Q/out/$LABEL" >> $C/$N.log 2>&1 || true
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    say "device fault lines in job $CHAIN_JOB_ID's log: stopped, no retry"; FAIL=99; break; fi
  if [ "$CHAIN_JOB_EXIT" = 0 ]; then FAIL=0; break; fi
  [ "$CHAIN_JOB_EXIT" = 7 ] || { FAIL=6; break; }  # only a stop by the clock or a preempt is resumed
done
say "$N: chain ends with $FAIL"
exit $FAIL
