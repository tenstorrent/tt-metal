#!/bin/bash
# t793 chain on blx04 for the batched rows: one broker job at a time for each line of a plan file (run793alt.sh),
# resubmitted (at most 12 tries) while a cell's done file is missing and the job made progress (a cell finished,
# more gens) or was preempted or cancelled (users go first on blx04: FastH3 jobs are preemptable, and sulphur's
# users-first guard cancels a queued one). It submits only while the broker shows no running or queued job, so its
# job starts at once instead of queueing. Relaunch unchanged after a reboot: chainlib adopts jobs already submitted.
# A unit that fails is counted and the chain goes on; two failed units in a row or a device fault stop it (no retry).
# Usage: chain793alt.sh <plan>    plan lines: <key> <model> <cells> <cycles> <min_cycles> <switch_steps>
set -eo pipefail
PLAN=${1:?plan}; N=$(basename "$PLAN" .plan)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t793; O=$R/out_alt
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=320; CHAIN_SUBMIT_WAIT=45
FAIL=0; STREAK=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
broker_idle() {  # read-only: no job line between RUNNING and RECENT in the broker's status
  ! tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^RECENT/p' | grep -qE '^ +[0-9]+ '
}
idle_wait() { local i; for i in $(seq 480); do broker_idle && return 0; sleep 30; done; return 1; }  # up to 4 h
while read -r key model cells cycles minc swst; do
  case "$key" in ''|\#*) continue;; esac
  spec=$D/spec-$N-$key.txt; ok=0
  cdir() { local frames task arms; IFS=: read -r frames task arms <<<"$1"; echo $O/${model}_f${frames}_$task/$arms; }
  gens() { local n=0 c f; for c in ${cells//,/ }; do f=$(cdir $c)/results.jsonl; [ -f $f ] && n=$((n + $(wc -l < $f))); done; echo $n; }
  left() { local n=0 c; for c in ${cells//,/ }; do [ -e $(cdir $c)/done ] || n=$((n + 1)); done; echo $n; }
  [ "$(left)" != 0 ] || { echo "$key already done" >> $D/$N.results; continue; }
  printf 'ID=t793-%s\nTASK=t793\nCONFIG=t793-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run793alt.sh %s %s %s %s %s\n' \
    "$key" "$key" $R /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml $D $model "$cells" "$cycles" "$minc" "$swst" > $spec
  for t in $(seq 12); do
    g=$(gens); l=$(left)
    # an adopted job (a relaunch) is taken as it is; a new one waits for an empty broker first
    awk -F'\t' -v k="$key.$t" '$1 == k { f = 1 } END { exit !f }' "$CHAIN_STATE" 2>/dev/null || idle_wait < /dev/null || { echo "$key.$t: blx04 broker busy for 4 h: stopped" >> $D/$N.results; break; }
    rc=0; chain_job $key.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t793-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc gens=$(gens) cells_left=$(left) $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    sleep 45  # box order: the other FastH3 chains retry their submits about every 45 s; let them in first
    [ "$(left)" = 0 ] && { ok=1; break; }
    if [ "$(left)" -lt "$l" ] || [ "$(gens)" -gt "$g" ]; then continue; fi
    if echo "$CHAIN_JOB_STATUS" | grep -qiE 'preempt|killed|cancel'; then sleep 120; continue; fi
    echo "$key.$t made no progress" >> $D/$N.results; break
  done < /dev/null
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t793-$N-$key "$key ok=$ok last job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT cells_left=$(left)" || true
  if [ $ok = 1 ]; then STREAK=0; else FAIL=$((FAIL + 1)); STREAK=$((STREAK + 1)); fi
  [ $STREAK -lt 2 ] || { echo "two failed units in a row: stopped" >> $D/$N.results; exit 0; }
done < "$PLAN"
