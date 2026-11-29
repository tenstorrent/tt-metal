#!/bin/bash
# t1007 chain on blx04 (#997's chain997.sh): one broker job per label (run1007.sh), 600 s limit, preemptable.
#   chain1007.sh <name> <commit> <label>...
# A label that fails (not out of time, exit 7) ends the chain: the next label would likely fail the same way.
# A job a user's job preempted (status killed) or that ran out of its own time (exit 7) is resubmitted and resumes
# (clips already saved are skipped), at most 3 tries a label.
# A cell the exabox chain took (claimlib.sh) is skipped.
# Refused submits (a hold on blx04, a stream, FastH3's queue order, the disk gate) are retried every 45 s for up to 7 h: sulphur's
# test hold of 19:38 PST 11-28 can stand until 01:38 PST 11-29.
# Launch: ttp detach chain1007<name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1007/chain1007.sh <name> <commit> <label>...
# State: chain1007<name>.state, results: chain1007<name>.results, per label chain1007<name>.<label>.end (the job's
# exit code), end marker: chain1007<name>.done (0 = every label ended 0)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1007; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain1007${1:?name}; SHA=${2:?commit}; shift 2
export FH_URGENT_TASK=t1007
source $P/harness/templates/chain/chainlib.sh
source $D/claimlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=$#
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
submit_claim() { local out rc; out=$($D/blx04-submit.sh "$1" 2>&1) && rc=0 || rc=$?; echo "$out"; ! grep -q '^job=' <<<"$out" || took $label blx04; return $rc; }
# T1007_OUT=out025 for the q labels (run1007.sh)
clips() { ls $R/${T1007_OUT:-out}-${SHA:0:12}/*/*.mp4 2>/dev/null | grep -vc '\.tmp\.mp4' || true; }
# T1007_IDLE=1 (run 3660): from 08:58 PST 11-29 sulphur's window 6225 (ordered by the user: FastH3 and Quad pause their
# blx04 jobs; live job hold_window.sh in `ttp machines activity blx04`) cancelled every smarton job waiting in blx04's
# queue (broker log "[CANCELLED before it started] cancelled by smarton"). A hold on the box is a wait, never a try:
# the chain waits while fasth3-blx04-users-first exits 75 (the same check device-lint runs in blx04-submit.sh), which
# counts against nothing and ends only at the landing deadline (T1007_END); once the hold is gone the label queues
# like any other job. A job cancelled in the queue uses no try either (the next submit waits 2 min; at most 40 a
# chain), a label gets 6 tries, and the state keys are <label>.i<n>, so the cancelled jobs of the first launch are
# not adopted.
qcancelled() { local L; L=$(ls -t /var/log/tt-device-broker/*_"$1".log 2> /dev/null | head -1)
  [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; }
for label in "$@"; do
  limit=600; budget=
  [ $label != qconv ] || limit=900  # the one conversion job (run1007.sh, blx04-submit.sh): never more
  spec=$D/spec-$label.txt
  printf 'ID=t1007-%s\nTASK=t1007\nCONFIG=t1007-%s\nTIMEOUT=%s\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1007.sh %s %s%s\n' \
    "$label" "$label" "$limit" $R $P/t636/env636.yaml $D "$label" "$SHA" "${budget:+ $budget}" > $spec
  skip=
  tries=3; [ -z "${T1007_IDLE:-}" ] || tries=6
  t=1; a=0
  while [ $t -le $tries ]; do
    key=$label.$t; a=$((a + 1)); [ -z "${T1007_IDLE:-}" ] || key=$label.i$a
    CHAIN_JOB_ID=; CHAIN_JOB_STATUS=; CHAIN_JOB_EXIT=
    # a cell runs on one box only (claimlib.sh): the claim is held while we submit and kept once a job is accepted
    n=0; while :; do
      if [ -n "${T1007_IDLE:-}" ]; then h=0; $P/harness/bin/fasth3-blx04-users-first > /dev/null 2>&1 || h=$?
        if [ $h = 75 ]; then [ "$(date +%s)" -lt ${T1007_END:-1796011680} ] || break; sleep 120; continue; fi; fi
      take $label blx04 || { skip=1; break; }
      rc=0; chain_job $key submit_claim $spec < /dev/null || rc=$?
      [ -z "$CHAIN_JOB_ID" ] || break
      [ "$(owner $label)" = blx04 ] || gave_up $label blx04
      n=$((n + 1)); [ $n -lt 560 ] || break
      sleep 90
    done
    [ -z "$skip" ] || break
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$label" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1007-safety "device fault after our job $CHAIN_JOB_ID ($label): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    if [ -n "${T1007_IDLE:-}" ] && [ "$CHAIN_JOB_STATUS" = killed ] && qcancelled "$CHAIN_JOB_ID"; then
      qc=$((${qc:-0} + 1))
      echo "$label job=$CHAIN_JOB_ID cancelled in the queue before it started ($qc of 40 allowed a chain): no try used $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
      [ $qc -lt 40 ] || break
      sleep 120; continue
    fi
    echo "$label.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(clips) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ "$CHAIN_JOB_EXIT" = 0 ] && break
    [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_EXIT" = 7 ] || break
    sleep 60  # a user's job took the box (users go first) or the job ran out of time: the next try resumes
    t=$((t + 1))
  done
  [ -z "$skip" ] || { echo "$label: exabox has it, skipped" >> $D/$N.results; continue; }
  k=failure; [ "$CHAIN_JOB_EXIT" = 0 ] && k=result
  ttp progress report $k --key t1007-$label "blx04 job $CHAIN_JOB_ID ($label at ${SHA:0:11}): exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS, clips kept $(clips)" || true
  [ "$CHAIN_JOB_EXIT" = 0 ] || { FAIL=$((FAIL + 1)); echo "$label ended $CHAIN_JOB_EXIT" >> $D/$N.results; }
  echo "${CHAIN_JOB_EXIT:-none}" > $D/$N.$label.end
  if [ $label = qconv ]; then  # no rows without the converted weights
    [ "$CHAIN_JOB_EXIT" = 0 ] || { echo "chain stopped: qconv ended ${CHAIN_JOB_EXIT:-none}, no converted weights" >> $D/$N.results; break; }
    ttp note "t1007: the converted weights of v1tm025 (0.25 fuse) are ready for tasks 1007 and 997, one copy: $(tr '\n' ' ' < /home/smarton/fasth3/data/shared/v1tm025/CONVERTED.ok | cut -c1-600)" || true
  fi
  # T1007_FAILS_STOP=2 (the q labels: two pipelines, six job kinds): the chain goes on after one failed label and
  # stops after two in a row
  case $CHAIN_JOB_EXIT in 0|7) bad=0 ;; *) bad=$((${bad:-0} + 1))
    [ $bad -lt ${T1007_FAILS_STOP:-1} ] || { echo "chain stopped after $label" >> $D/$N.results; break; } ;; esac
done
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
