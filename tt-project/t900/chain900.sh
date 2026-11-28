#!/bin/bash
# t900 chain on blx04 (from t902's chain902.sh): one broker job at a time, the sets taking turns until each is done:
#   clips  run900.sh c243: the four arms' 10 s clips, text and image jobs (#900)
#   rep    rep900.sh: the unprofiled call-time replay of the base, c1 and ltx kernel arms (#904, #905 step 1)
# then, only when rep900.py says #904's cut saves 0.1 ms a call or more with identical output:
#   e2e    run900.sh e243: sol22 text clips on the c1 kernels (#904's e2e pair)
# A job that ends out of time with progress kept (exit 7) is resubmitted; a set stops after its tries, after two jobs
# in a row without progress, or on a guard refusal (exit 3). Users' jobs and the other FastH3 chains share the broker:
# blx04-submit.sh refuses while it may not submit and chain_job tries again. Relaunch unchanged after a reboot:
# chainlib adopts jobs already submitted. A device fault stops the chain (no retry).
# Launch: ttp detach chain900 --idle-ok "waits on the blx04 broker" -- bash tt-project/t900/chain900.sh
# State: chain900.state, results: chain900.results, end marker: chain900.done (0 = every set done)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t900; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain900
export FH_URGENT_TASK=t900  # #900 is urgent (message id 1281): fasth3-blx04-locked-run lets its chain queue beside one other FastH3 job
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=900; CHAIN_SUBMIT_WAIT=40; CHAIN_PLAN=8
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
lines() { local n=0 f; for f in "$@"; do [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done; echo $n; }
cells_left() { local c n=0; for c in "$@"; do [ -e $R/out/$c/done ] || n=$((n + 1)); done; echo $n; }
left_clips() { cells_left f243_t2v f243_fl2v; }
left_e2e() { cells_left f243_t2v_c1; }
left_rep() { local b n=0 i=0; for b in ltx base c1 c1 base ltx; do i=$((i + 1)); [ -e $R/rep/b${i}_$b/done ] || n=$((n + 1)); done; echo $n; }
prog_clips() { lines $R/out/f243_t2v/results.jsonl $R/out/f243_fl2v/results.jsonl; }
prog_e2e() { lines $R/out/f243_t2v_c1/results.jsonl; }
prog_rep() { lines $R/rep/b*/results.jsonl; }
declare -A TRY STOP IDLE MAXT=([clips]=6 [rep]=4 [e2e]=3)
one() {  # <set>: one job of the set; 1 when the set is done or stopped
  local s=$1 before rc ev t0 k
  [ -z "${STOP[$s]}" ] && [ "$(left_$s)" != 0 ] || return 1
  TRY[$s]=$(( ${TRY[$s]:-0} + 1 )); k=$s.${TRY[$s]}
  [ ${TRY[$s]} -le ${MAXT[$s]} ] || { STOP[$s]="its ${MAXT[$s]} jobs are used up"; return 1; }
  before=$(prog_$s); rc=0; t0=$SECONDS; chain_job $k $D/blx04-submit.sh $D/spec-$s.txt < /dev/null || rc=$?
  if [ -n "$CHAIN_JOB_ID" ] && [ $((SECONDS - t0)) -ge 15 ] \
    && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
    printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$k" "$ev" > $D/$N.safety_stop
    ttp progress report failure --key t900-safety "device fault after our job $CHAIN_JOB_ID ($k): stopped, no retry" || true
    FAIL=99; exit 0
  fi
  echo "$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc left=$(left_$s) rows=$before->$(prog_$s) box=blx04 $(now)" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || { STOP[$s]="no job (chain_job rc $rc)"; return 1; }
  [ $((SECONDS - t0)) -ge 15 ] || return 0  # a job an earlier driver already saw ending: nothing new to judge
  ttp progress report result --key t900-$k "$k job $CHAIN_JOB_ID exit $CHAIN_JOB_EXIT: $s left $(left_$s), rows $before->$(prog_$s)" || true
  [ "$CHAIN_JOB_EXIT" != 3 ] || { STOP[$s]="guard refusal (exit 3) in job $CHAIN_JOB_ID"; return 1; }
  if [ "$(prog_$s)" -le "$before" ] && [ "$CHAIN_JOB_EXIT" != 7 ] && [ "$CHAIN_JOB_EXIT" != 0 ]; then
    # killed before any progress: a user's job took the box (users go first); it costs no strike
    if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then sleep 120
    else IDLE[$s]=$(( ${IDLE[$s]:-0} + 1 )); [ ${IDLE[$s]} -lt 2 ] || STOP[$s]="two jobs without progress, last $CHAIN_JOB_ID exit $CHAIN_JOB_EXIT"; fi
  else IDLE[$s]=0; fi
  sleep 45  # box order: let the other chains' submits in first
  return 0
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
while :; do
  ran=0
  for s in clips rep; do one $s && ran=1 || true; done
  [ $ran = 1 ] || break
done
if [ "$(left_rep)" = 0 ] && python3 $D/rep900.py $R/rep --gate > $D/gate.txt 2>&1; then
  echo "gate passed: $(tail -1 $D/gate.txt)" >> $D/$N.results
  while one e2e; do :; done
else
  echo "gate not passed, no e2e set: $(tail -1 $D/gate.txt 2>/dev/null)" >> $D/$N.results
fi
for s in clips rep e2e; do
  [ -z "${STOP[$s]}" ] || { FAIL=$((FAIL + 1)); echo "$s stopped: ${STOP[$s]}" >> $D/$N.results
    ttp progress report failure --key t900-$s-stop "$s stopped: ${STOP[$s]}; left $(left_$s)" || true; }
done
echo "chain done fail=$FAIL $(now)" >> $D/$N.results
