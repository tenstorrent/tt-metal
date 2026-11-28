#!/bin/bash
# t926 chain on blx04 for clip926.sh (the 10 s clip A/B of the sparse ring SDPA's planning, from t890's chain890.sh):
# one broker job at a time, submitted again (at most 5 jobs) until one exits 0. A job loads the model once and runs
# one arm's block (serial, then group; 12 timed clips each fit one job when the kernel cache is warm), a later job
# resumes the block or starts the next arm from the clips already in $R/clip/results.jsonl. It stops after 2 jobs in
# a row that added no clip. A refused submit (box busy, another FastH3 job there, a t926 job of chain926.sh waiting
# or running: the broker lock allows one t926 job at a time) is retried every minute for 2 h, so this chain may be
# launched while chain926 runs: it takes the box between its jobs. Relaunch unchanged after a reboot: chainlib adopts
# the job already submitted.
# Launch: ttp detach chainclip926 --idle-ok "waits on the blx04 broker" -- bash tt-project/t926/chainclip926.sh
# State: chainclip926.state, results: chainclip926.results, end marker: chainclip926.done (0 = ok, 99 = device fault)
set -eo pipefail
N=chainclip926
D=$(cd "$(dirname "$0")" && pwd); SPEC=$D/spec-clip926.txt
R=/home/smarton/fasth3/data/t926; RES=$R/clip/results.jsonl
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=5
FAIL=1
trap 'echo $FAIL > "$M"' EXIT
mkdir -p $R/clip/batch $R/tmp $R/home   # the job's work dir; nothing else is in it yet
clips() { local n; n=$(grep -c '^{"arm"' $RES 2>/dev/null || true); echo ${n:-0}; }
device_fault_after() {
  local id=$1 L; sleep 120
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  tt-device-mcp status 30 2>&1 | sed -n '/^RECENT/,$p' | awk -v id="$id" '$3 ~ /^[0-9]+$/ && $3+0 > id+0' \
    | grep -iE 'power-cycle|fell off' && return 0
  return 1
}
idle=0; c0=$(clips)
for t in 1 2 3 4 5; do
  rc=0; chain_job $N.$t $D/blx04-submit926.sh $SPEC < /dev/null || rc=$?
  c1=$(clips)
  echo "$N.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips $c0 -> $c1" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || break
  [ $rc != 0 ] || { FAIL=0; break; }
  if ev=$(device_fault_after "$CHAIN_JOB_ID"); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop; FAIL=99; break
  fi
  if [ "$c1" -gt "$c0" ]; then idle=0; else idle=$((idle + 1)); fi
  [ $idle -lt 2 ] || break
  c0=$c1
done
