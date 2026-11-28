#!/bin/bash
# t900 second chain on blx04 (chain900.sh's loop for one set, beside it): run900.sh h243, the four arms' text-job
# clips on the task head merged with ltx-rt as it moved during the task (#769's LoFi default): step times on what
# would land. One broker job at a time; a job out of time with progress kept (exit 7) is resubmitted, at most 3 jobs.
# Launch: ttp detach chain900h --idle-ok "waits on the blx04 broker" -- bash tt-project/t900/chain900h.sh
# State: chain900h.state, results: chain900h.results, end marker: chain900h.done (0 = the cell is done)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t900; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain900h
export FH_URGENT_TASK=t900
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=900; CHAIN_SUBMIT_WAIT=40; CHAIN_PLAN=3
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
C=$R/out/f243_t2v_head
rows() { [ -f $C/results.jsonl ] && wc -l < $C/results.jsonl || echo 0; }
idle=0
for try in 1 2 3; do
  [ ! -e $C/done ] || break
  before=$(rows); rc=0; chain_job head.$try $D/blx04-submit.sh $D/spec-head.txt < /dev/null || rc=$?
  echo "head.$try job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc rows=$before->$(rows) box=blx04 $(now)" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || { FAIL=1; break; }
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    echo "job $CHAIN_JOB_ID: device fault, stopped" > $D/$N.safety_stop
    ttp progress report failure --key t900-head-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; break
  fi
  ttp progress report result --key t900-head.$try "head.$try job $CHAIN_JOB_ID exit $CHAIN_JOB_EXIT: rows $before->$(rows)" || true
  [ "$CHAIN_JOB_EXIT" != 3 ] || { FAIL=1; break; }
  if [ "$(rows)" -le "$before" ] && [ "$CHAIN_JOB_EXIT" != 7 ] && [ "$CHAIN_JOB_EXIT" != 0 ]; then
    idle=$((idle + 1)); [ $idle -lt 2 ] || { FAIL=1; break; }; sleep 120
  fi
  sleep 45
done
[ -e $C/done ] || FAIL=${FAIL/#0/1}
echo "chain done fail=$FAIL $(now)" >> $D/$N.results
