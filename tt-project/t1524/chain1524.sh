#!/bin/bash
# chain1524.sh [round]: task 1524's three blx04 broker jobs in order (j1, j2, j3), one in the broker's line at a time.
# Launch: ttp detach chain1524 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1524/chain1524.sh
# Rules:
#  - a job is submitted once. A job that ran our script is never submitted again by this chain, whatever its end.
#    Only a job that never started (expired in the queue with a host reboot, or cancelled before it started) is
#    submitted again, at most twice.
#  - a job that does not end with exit 0 stops the chain; chain1524.failed then names the job, its broker log and our log.
#  - chain1524.done is written when the chain ends, whatever the outcome: one line per job (id, rc).
#  - a relaunch unchanged (after a reboot) adopts what the state file records and submits nothing twice.
#  - to go on by hand after a stopped job (exit 7 = cut by a signal or the clock, kept arms stay): `chain1524.sh 2`;
#    a round skips every job whose job-<job>/done file exists.
# rc of a job: 0 ended with exit 0; 1 ended otherwise; 11 every submission refused; 13 the CPU input check failed
# (nothing submitted); 14 an earlier chain died inside a submit call (resolve by hand); 255 the host stayed out of reach.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); N=chain1524; R=/home/smarton/fasth3/data/t1524; ROUND=${1:-1}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; F=$D/$N.failed; rm -f "$M" "$F"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=240; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=3
declare -A line; worst=0
finish() {
  for j in j1 j2 j3; do echo "$j ${line[$j]:-id=none rc=not-run}"; done > "$M.part"
  mv -f "$M.part" "$M"
}
trap finish EXIT
say() { echo "$(date '+%F %T') $*" | tee -a "$D/$N.results"; }
for j in j1 j2 j3; do
  key=$N.r$ROUND.$j
  if [ -e "$R/job-$j/done" ] && ! grep -q "^$key\.[0-9]" "$CHAIN_STATE" 2>/dev/null; then
    line[$j]="id=none rc=0 status=done-already"; say "$j: done already ($R/job-$j/done), not submitted"; continue
  fi
  if ! bash "$D/run1524.sh" $j check >> "$D/$N.log" 2>&1; then
    worst=13; line[$j]="id=none rc=13 status=input-check-failed"
    say "$j: input check failed, nothing submitted: $(tail -1 "$D/$N.log")"
    printf '%s\n' "job=$j" "rc=13" "why=input check failed, nothing submitted" "log=$D/$N.log" > "$F"
    break
  fi
  try=1
  while :; do
    rc=0; CHAIN_JOB_ID=; CHAIN_JOB_STATUS=; CHAIN_JOB_EXIT=
    chain_job $key.$try "$D/blx04-submit.sh" "$D/spec-$j.txt" < /dev/null || rc=$?
    id=${CHAIN_JOB_ID:-}; L=
    [ -z "$id" ] || L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
    never=
    [ "${CHAIN_JOB_STATUS:-}" != expired ] || never="expired in the queue"
    if [ "${CHAIN_JOB_STATUS:-}" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then never="was cancelled before it started"; fi
    [ -n "$never" ] && [ $try -lt 3 ] || break
    say "$j: job ${id:-none} $never (our script did not run); submitted again"
    try=$((try + 1)); sleep 60
  done
  line[$j]="id=${id:-none} rc=$rc status=${CHAIN_JOB_STATUS:-?} exit=${CHAIN_JOB_EXIT:-?}"
  say "$j: ${line[$j]}"
  if [ $rc != 0 ]; then
    worst=$rc
    printf '%s\n' "job=$j" "id=${id:-none}" "rc=$rc" "status=${CHAIN_JOB_STATUS:-?}" "exit=${CHAIN_JOB_EXIT:-?}" \
      "broker_log=${L:-none}" "our_log=$R/job-$j/run.last.log" "arms=$R/job-$j/arms.jsonl" \
      "note=exit 7 is a job cut by a signal or the clock (kept arms stay; chain1524.sh $((ROUND + 1)) would go on, but that is one more device job: the caller decides); 6 a failed test; 3 a missing input; rc 11 nothing was submitted (the box stayed held)" > "$F"
    break
  fi
done
exit $worst
