#!/bin/bash
# chain1655.sh <name> <label> <plan> [<max jobs, default 3>]: task 1655's author's-branch job (runfl1655.sh,
# drive_flash1655.py). One blx04 broker job at a time (600 s, preemptable): HyperFlow Flash as pshah/hyperflow-flash at
# 4bf18ea1f153 runs it, hedgehog first + last picture, 6 forwards, the clips of the plan in their order. The order is
# one job: a next job only when the one before was stopped by the clock or a preempt (exit 7) AND the plan's first clip
# is still missing. The broker's pending update is left to the harness's own update hold (device-lint: a refused submit
# is tried again by chain_job, 120 times 120 s apart). From tt-project/t1642/chainfl1642.sh.
# After the jobs: post1655.sh (CPU, through fasth3-cpu) writes the rows, stills and pairs; its rc goes to <name>.post.rc.
# State, log and specs: /home/smarton/fasth3/data/t1655/chain (not in the repo). After a reboot start it again the
# same way: chain_job adopts the job on record.
# Exit 0 = every clip of the plan; 2 = the first clip is there, a later one did not fit the job; 1 = jobs used up;
# 6 = a job failed; 12 no job; 13 input check; 99 device fault lines.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" <name> -- bash tt-project/t1655/chain1655.sh <name> <label> <plan> [<max>]
set -o pipefail
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; MAX=${4:-3}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1655; Q=/home/smarton/fasth3/data/t1655; C=$Q/chain
SHA=4bf18ea1f1538661292cdb6167b1870b8fb50eb4; RUN=runfl1655.sh; CFG=flash-t1655-author-shapes
REASON="the author's branch tree (commit 4bf18ea1f153) is built and proven only on blx04; a lane copy was tried first (151 G of converted leaves, both lanes held)"
NPLAN=$(echo "$PLAN" | tr ',' '\n' | grep -vc '^w')
T1=$(echo "$PLAN" | tr ',' '\n' | grep -v '^w' | head -1)
export FASTH3_BLX04_REASON=${FASTH3_BLX04_REASON:-$REASON}
mkdir -p $C $Q/out || exit 3
source "${CHAINLIB:-$P/harness/templates/chain/chainlib.sh}"
CHAIN_STATE=$C/$N.state; CHAIN_LOG=$C/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=1
now() { TZ=America/Toronto date '+%H:%M %Z'; }
say() { echo "$(now) $*" | tee -a $C/$N.log; }
kept() { ls $Q/out/$LABEL/$LABEL-ex4s-*.json 2>/dev/null | grep -c . || true; }
FIRST=$Q/out/$LABEL/$LABEL-$T1.json
spec=$C/spec-$N.txt
# The broker time limit is 600, the cap (this job's device time is not measured); runfl1655.sh gets 570 s as its budget.
printf 'ID=flash-t1655-%s\nTASK=t1655\nCONFIG=%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s %s 570 %s -\n' \
  $N $CFG $Q $P/t636/env636.yaml $D $RUN $SHA $LABEL "$PLAN" > $spec.tmp && mv $spec.tmp $spec
FAIL=1
for k in $(seq 1 $MAX); do
  bash $D/$RUN $SHA $LABEL check "$PLAN" - >> $C/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $C/$N.log)"; FAIL=13; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; rc=0
  chain_job $N.$k $D/blx04-submit.sh $spec < /dev/null || rc=$?
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job (rc=$rc): every submit was refused or the broker lost it"; FAIL=12; break; }
  say "$N.$k blx04 job $CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} exit ${CHAIN_JOB_EXIT:--}, $(kept) clips kept, host load1 $(cut -d' ' -f1 /proc/loadavg)"
  ttp progress report result --key "$N.$k" "task 1655 author's branch: blx04 job $CHAIN_JOB_ID exit ${CHAIN_JOB_EXIT:--}, $(kept) of $NPLAN clips kept in $Q/out/$LABEL" >> $C/$N.log 2>&1 || true
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    say "device fault lines in job $CHAIN_JOB_ID's log: stopped, no retry"; FAIL=99; break; fi
  if [ "$CHAIN_JOB_EXIT" = 0 ]; then FAIL=0; break; fi
  [ "$CHAIN_JOB_EXIT" = 7 ] || { FAIL=6; break; }  # only a stop by the clock or a preempt is resumed
  if [ -e $FIRST ]; then say "the first clip ($T1) is there and a later one did not fit the job: no further job (the order is one job)"; FAIL=2; break; fi
done
say "$N: jobs end with $FAIL, $(kept) of $NPLAN clips"
if [ "$(kept)" -gt 0 ]; then
  prc=0; FL_A=$LABEL bash $D/post1655.sh "$PLAN" >> $C/$N.post.log 2>&1 < /dev/null || prc=$?
  echo $prc > $C/$N.post.rc; say "$N: post1655.sh ends with $prc (log $C/$N.post.log)"
fi
say "$N: chain ends with $FAIL"
exit $FAIL
