#!/bin/bash
# chainfl1642.sh <name> <label> <plan> [<max jobs, default 3>]: the author's tree on task 1622's 15 s first + last request
# (coordinator update of 07:45 EST 12-09; runfl1642.sh, drive_flash1642fl.py). One blx04 broker job at a time (600 s,
# preemptable): HyperFlow Flash as pshah/hyperflow-flash at 4bf18ea1f153 runs it, hedgehog start + last picture, seed 44,
# 6 forwards, at 1536x672 and, if it fits the same job, at 768x1344. A next job only when the one before was stopped by
# the clock or a preempt (exit 7) AND the 1536x672 clip is still missing: the order is one job, 768x1344 only if both fit.
# Broker update guard (tt-buddy's note d2091bcd7ac0847f, relayed): before every submit field 2 of
# /opt/tt-device-broker/pending-head is read against /opt/tt-device-broker/installed.sha (read only). While they differ
# nothing is queued as long as any job runs or waits on the broker; once it is idle the chain waits until the two match,
# at most 3 minutes of idle, then submits. The serving job of ltx-host restarts within seconds of every other job's end,
# so the broker may never be idle: after GUARD_MAX seconds (30 min, one serving window and a margin) the chain goes on to
# the submit under the harness's own update hold, added 07:59 EST 12-09 (bin/fasth3-blx04-last-resort through
# device-lint: 180 s with no FastH3 job there, then one submit goes through). From chain1642.sh.
# State, log and specs: /home/smarton/fasth3/data/t1642/chain (not in the repo). After a reboot start it again the
# same way: chain_job adopts the job on record.
# Exit 0 = both clips; 2 = the 1536x672 clip is there, 768x1344 did not fit the job; 1 = jobs used up; 6 = a job failed;
# 12 no job; 13 input check; 99 device fault lines.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" <name> -- bash tt-project/t1642/chainfl1642.sh <name> <label> <plan> [<max>]
set -o pipefail
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; MAX=${4:-3}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1642; Q=/home/smarton/fasth3/data/t1642; C=$Q/chain
SHA=4bf18ea1f1538661292cdb6167b1870b8fb50eb4
# CHAIN_KIND: fl (default) = the 15 s first+last job (runfl1642.sh; one job, no further one once the 1536x672 clip is there);
# cam = the 10 s start-picture clips of task 1623's base arm for the camera read (runa1642.sh; jobs until every clip is there).
KIND=${CHAIN_KIND:-fl}
case $KIND in
  fl) RUN=runfl1642.sh; CFG=flash-t1642-author-firstlast
      REASON="the author's tree is staged and built only on the project host; one job, after the broker update below is installed";;
  cam) RUN=runa1642.sh; CFG=flash-t1642-author-camera10
      REASON="the author's tree (a built main with the author's branch) is staged only on the project host; the job is one of at most 600 s";;
  *) echo "unknown CHAIN_KIND $KIND"; exit 3;;
esac
NPLAN=$(echo "$PLAN" | tr ',' '\n' | grep -vc '^w')
export FASTH3_BLX04_REASON=${FASTH3_BLX04_REASON:-$REASON}
mkdir -p $C $Q/out || exit 3
source "${CHAINLIB:-$P/harness/templates/chain/chainlib.sh}"
CHAIN_STATE=$C/$N.state; CHAIN_LOG=$C/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=1
now() { TZ=America/Toronto date '+%H:%M %Z'; }
say() { echo "$(now) $*" | tee -a $C/$N.log; }
kept() { ls $Q/out/$LABEL/$LABEL-ex4s-*.json 2>/dev/null | grep -c . || true; }
FIRST=$Q/out/$LABEL/$LABEL-ex4s-z1536x672-n362-f6-e-s44.json
# The broker update guard. Returns 0 = go on to the submit (after GUARD_MAX seconds without an idle broker: under the
# harness's own update hold alone). A status read that fails counts as busy. GUARD_STATUS (tests): a file to read instead of the broker's status.
GUARD_MAX=${GUARD_MAX:-1800}; GUARD_IDLE=${GUARD_IDLE:-180}; GUARD_STEP=${GUARD_STEP:-15}
PEND=${GUARD_PEND:-/opt/tt-device-broker/pending-head}; INST=${GUARD_INST:-/opt/tt-device-broker/installed.sha}
busy() {  # 0 while any job runs or waits on the broker
  local st; st=$(if [ -n "${GUARD_STATUS:-}" ]; then cat "$GUARD_STATUS"; else timeout 30 tt-device-mcp status 2>&1; fi) || return 0
  echo "$st" | grep -q '^RUNNING' && echo "$st" | grep -q '^QUEUED' || return 0
  echo "$st" | awk '/^RUNNING/ {p=1; next} /^QUEUED/ {p=1; next} /^RECENT/ {p=0} p && $1 ~ /^[0-9]+$/ {n++} END {exit n ? 0 : 1}'
}
guard() {
  local t0=$(date +%s) idle0= want have told=
  while :; do
    want=$(awk 'NR==1 {print $2}' $PEND 2>/dev/null); have=$(head -1 $INST 2>/dev/null | tr -d '[:space:]')
    if [ -n "$want" ] && [ "$want" != "$have" ] && [ "$(cat $C/guard-waited 2>/dev/null)" = "$want" ]; then
      say "guard: broker update ${want:0:12} still pending; a chain of this task already waited $GUARD_MAX s for an idle broker: going on under the harness's own update hold"; return 0; fi
    if [ -z "$want" ] || [ "$want" = "$have" ]; then say "guard: no broker update pending (pending-head ${want:0:12}, installed ${have:0:12})"; return 0; fi
    if busy; then idle0=
      [ -n "$told" ] || { say "guard: broker update pending (pending-head ${want:0:12}, installed ${have:0:12}) and a job runs or waits: nothing queued"; told=1; }
    else
      [ -n "$idle0" ] || { idle0=$(date +%s); say "guard: broker idle, update still pending: waiting up to $GUARD_IDLE s for it"; }
      if [ $(( $(date +%s) - idle0 )) -ge $GUARD_IDLE ]; then say "guard: $GUARD_IDLE s idle and the update is not installed: submitting"; return 0; fi
    fi
    [ $(( $(date +%s) - t0 )) -lt $GUARD_MAX ] || { say "guard: the broker was never idle for $GUARD_IDLE s within $GUARD_MAX s (another job followed each time): going on under the harness's own update hold (180 s with no FastH3 job there, then one submit)"; echo "$want" > $C/guard-waited; return 0; }
    sleep $GUARD_STEP
  done
}
spec=$C/spec-$N.txt
# The broker time limit is 600, the cap (this job's device time is not measured); runa1642.sh gets 570 s as its budget.
printf 'ID=flash-t1642%s-%s\nTASK=t1642\nCONFIG=%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s %s 570 %s -\n' \
  $KIND $N $CFG $Q $P/t636/env636.yaml $D $RUN $SHA $LABEL "$PLAN" > $spec.tmp && mv $spec.tmp $spec
FAIL=1
for k in $(seq 1 $MAX); do
  bash $D/$RUN $SHA $LABEL check "$PLAN" - >> $C/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $C/$N.log)"; FAIL=13; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; rc=0
  # a job on record (a restart of this chain) is adopted without the guard: nothing new is queued for it
  grep -qs "^$N.$k " $CHAIN_STATE || guard
  chain_job $N.$k $D/blx04-submit.sh $spec < /dev/null || rc=$?
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job (rc=$rc): every submit was refused or the broker lost it"; FAIL=12; break; }
  say "$N.$k blx04 job $CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} exit ${CHAIN_JOB_EXIT:--}, $(kept) clips kept, host load1 $(cut -d' ' -f1 /proc/loadavg)"
  ttp progress report result --key "$N.$k" "task 1642 author $KIND: blx04 job $CHAIN_JOB_ID exit ${CHAIN_JOB_EXIT:--}, $(kept) of $NPLAN clips kept in $Q/out/$LABEL" >> $C/$N.log 2>&1 || true
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    say "device fault lines in job $CHAIN_JOB_ID's log: stopped, no retry"; FAIL=99; break; fi
  if [ "$CHAIN_JOB_EXIT" = 0 ]; then FAIL=0; break; fi
  [ "$CHAIN_JOB_EXIT" = 7 ] || { FAIL=6; break; }  # only a stop by the clock or a preempt is resumed
  if [ $KIND = fl ] && [ -e $FIRST ]; then say "the 1536x672 clip is there and 768x1344 did not fit the job: no further job (the order is one job)"; FAIL=2; break; fi
done
say "$N: chain ends with $FAIL"
exit $FAIL
