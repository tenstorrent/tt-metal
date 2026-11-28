#!/bin/bash
# t821 chain on blx04 for task #822: one broker job per line (run821.sh, 600 s, preemptable), in order:
#   after     LightX2V on this branch: warm-up with Sol on, two prompt lengths, then Sol off (asserts #822's claims)
#   before    the same on the tree before #822 (ed2adc7c6fd + the #794 pre-pass fix), record only
#   preset    10Eros-Max v1.0 on H3_SOL_PRESET=10eros-max, one 10 s text clip
#   presethf  HyperFlow on H3_SOL_ATTN=1 alone, one 10 s text clip
#   unit      the Sol pre-pass device tests of this branch
# Users' jobs and the other FastH3 chains share the broker: the submit script refuses while a FastH3 job runs or
# waits there, and chain_job tries again. A line killed by a user's job runs again (users go first).
# Relaunch unchanged after a reboot: chainlib adopts jobs already submitted. A device fault stops it (no retry).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t821; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain821; AFTER=$P/worktrees/t821; BEFORE=$R/base
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=5
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
line() {  # <key> <tree> <mode> <expect>
  local key=$1 spec=$D/spec-$1.txt t rc ev k=failure
  [ ! -e $R/out/$key/ok ] || { echo "$key already done" >> $D/$N.results; return 0; }
  printf 'ID=t821-%s\nTASK=t821\nCONFIG=t821-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run821.sh %s %s %s %s\n' \
    "$key" "$key" $R $P/t636/env636.yaml $D "$key" "$2" "$3" "$4" > $spec
  for t in 1 2 3; do
    rc=0; chain_job $key.$t $P/t828/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$key" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t821-safety "device fault after our job $CHAIN_JOB_ID ($key): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    echo "$key.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc rows=$(wc -l < $R/out/$key/results.jsonl 2>/dev/null || echo 0) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || break
    [ "$CHAIN_JOB_EXIT" = 0 ] && { touch $R/out/$key/ok; k=result; break; }
    [ "$CHAIN_JOB_STATUS" = killed ] || break  # a failed job is a result to read, not to repeat
    sleep 120
  done
  [ $k = result ] || { FAIL=$((FAIL + 1)); echo "$key not passed" >> $D/$N.results; }
  ttp progress report $k --key t821-$key "$key: last job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT, rows in $R/out/$key/results.jsonl" || true
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $D/$N.results; FAIL=11; exit 0; }
  sleep 120; done
line after $AFTER len after
line before $BEFORE len before
line preset $AFTER preset after
line presethf $AFTER presethf after
line unit $AFTER unit after
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/$N.results
