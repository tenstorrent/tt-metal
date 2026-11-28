#!/bin/bash
# t973 chain on blx04 (from t962's chain962.sh): broker jobs, one at a time (run973.sh, one model load each), one per
# plan named on the command line as <plan>:<commit> (chain973.sh a eros:<sha> hyperflow:<sha>; the first word names
# the chain's files, chain973<name>.*, kept in the data folder so they outlive the run folder). A job a user's job
# stopped, or one that ran out of its 600 s before its last cell (the kernels it compiled are cached for the next),
# is submitted again, up to 3 jobs a plan; one that ran and failed is not. Relaunch unchanged after a reboot:
# chainlib adopts a job already submitted.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t962; P=/home/smarton/fasth3/tt-metal/tt-project
C=$R/chain973; mkdir -p $C
N=chain973${1:?name}; shift
source $P/harness/templates/chain/chainlib.sh
M=$C/$N.done; rm -f "$M"
CHAIN_STATE=$C/$N.state; CHAIN_LOG=$C/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=160; CHAIN_SUBMIT_WAIT=45; CHAIN_PLAN=$#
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
  n=$((n + 1)); [ $n -le 240 ] || { echo "blx04 still held or not healthy after 8 h: nothing submitted" >> $C/$N.results; FAIL=11; exit 0; }
  [ $((n % 15)) != 1 ] || ttp progress report refusal --key t973-chain --resource blx04-device "fasth3-box-health blx04 does not pass yet" || true
  sleep 120; done
line() {  # <plan> <commit>
  local plan=$1 sha=$2 spec=$C/spec-$1.txt ok=0 t rc ev O=$R/out/${2:0:12}/$1
  printf 'ID=t973-%s\nTASK=t973\nCONFIG=t973-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run973.sh %s %s\nNEEDS=%s\n' \
    "$plan" "$plan" $R $P/t636/env636.yaml $D "$plan" "$sha" /home/smarton/models/minimax-h3 > $spec
  for t in 1 2 3; do
    rc=0; chain_job $plan.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s (%s): %s\n' "$CHAIN_JOB_ID" "$plan" "$ev" > $C/$N.safety_stop
      ttp progress report failure --key t973-safety "device fault after our job $CHAIN_JOB_ID ($plan): stopped, no retry" || true
      FAIL=99; exit 0
    fi
    [ -e $O/done ] && [ "$CHAIN_JOB_EXIT" = 0 ] && ok=1
    echo "$plan.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc done=$([ -e $O/done ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && echo yes || echo no) lines=$(wc -l < $O/results.jsonl 2>/dev/null || echo 0) box=blx04 $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $C/$N.results
    if [ $ok = 1 ]; then ttp progress report result --key t973-chain "$plan job $CHAIN_JOB_ID passed with every cell served" || true; break; fi
    if [ "$CHAIN_JOB_STATUS" = killed ]; then
      ttp progress report refusal --key t973-chain --resource blx04-device "job $CHAIN_JOB_ID ($plan) stopped by a user's job: submitted again" || true
      sleep 120  # a user's job took the box (users go first): the next try waits its turn
    elif [ "$CHAIN_JOB_EXIT" = 0 ] && [ -e $O/stopped ]; then
      ttp progress report result --key t973-chain "job $CHAIN_JOB_ID ($plan) ran out of its 600 s ($(cat $O/stopped)): once more on the kernels it cached" || true
    else
      ttp progress report failure --key t973-chain "job $CHAIN_JOB_ID ($plan) status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc" || true
      break
    fi
  done
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); echo "$plan failed" >> $C/$N.results; }
}
LEAF=/home/smarton/fasth3/data/t648/dit_cache/eros/minimax-h3/comfy_pruned_10Eros_Max_h3_8stepTURBO_beta7_fix1_40265608072_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
for a in "$@"; do line "${a%%:*}" "${a##*:}"
  [ "${a%%:*}" = rebuild ] || continue
  # the rebuild plan only loads (run973.sh): no proof job goes out on missing weights
  [ $FAIL = 0 ] && [ -r $LEAF/cache_dict.json ] || { FAIL=$((FAIL + 1)); echo "weights not rebuilt at $LEAF: no proof job submitted" >> $C/$N.results; break; }
  ttp note "eros weights cache rebuilt $(TZ=America/Los_Angeles date '+%H:%M PST') (blx04 job $CHAIN_JOB_ID; /home/smarton/fasth3/data/t648/dit_cache/eros)" || true
done
echo "chain done fail=$FAIL $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $C/$N.results
