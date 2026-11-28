#!/bin/bash
# t974 chain on blx04 (from t972's chain972.sh): run974.sh <plan> <commit> as one broker job; a job out of time with
# clips kept (exit 7) is resubmitted, at most 4 jobs (one expected: more when a user's job preempts ours or the
# kernel cache is cold for a shape). Then post974.sh <plan>, if it is there (CPU only).
#   chain974.sh <plan>          the spec is spec-<plan>.txt beside this script
# Launch: ttp detach chain974<plan> --idle-ok "waits on the blx04 broker" -- bash tt-project/t974/chain974.sh <plan>
# State: chain974<plan>.state, results: chain974<plan>.results, end marker: chain974<plan>.done (0 = the plan is done)
set -eo pipefail
PL=${1:?plan}
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t974; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain974$PL
export FH_URGENT_TASK=t974
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=900; CHAIN_SUBMIT_WAIT=40; CHAIN_PLAN=2
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
rows() { { cat $R/out/$PL/f*/results.jsonl 2>/dev/null || true; } | wc -l; }
ended() { [ -e $R/out/$PL/all.done ]; }
idle=0
for try in 1 2 3 4; do
  ! ended || break
  before=$(rows); rc=0; chain_job $PL.$try $D/blx04-submit.sh $D/spec-$PL.txt < /dev/null || rc=$?
  echo "$PL.$try job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc rows=$before->$(rows) box=blx04 $(now)" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || { FAIL=1; break; }
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    echo "job $CHAIN_JOB_ID: device fault, stopped" > $D/$N.safety_stop
    ttp progress report failure --key t974-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; break
  fi
  ttp progress report result --key t974-$PL.$try "$PL.$try job $CHAIN_JOB_ID exit $CHAIN_JOB_EXIT: rows $before->$(rows)" || true
  [ "$CHAIN_JOB_EXIT" != 3 ] || { FAIL=1; break; }
  if [ "$(rows)" -le "$before" ] && [ "$CHAIN_JOB_EXIT" != 7 ] && [ "$CHAIN_JOB_EXIT" != 0 ]; then
    idle=$((idle + 1)); [ $idle -lt 2 ] || { FAIL=1; break; }; sleep 120
  fi
  sleep 45
done
if ended; then
  echo "$PL clips done $(now)" >> $D/$N.results
  if [ -e $D/post974.sh ]; then
    rc=0; bash $D/post974.sh $PL > $D/$N.post.log 2>&1 || rc=$?
    echo "post974 $PL rc=$rc $(now)" >> $D/$N.results
  fi
else
  FAIL=${FAIL/#0/1}; echo "$PL clips NOT done fail=$FAIL $(now)" >> $D/$N.results
fi
echo "chain done fail=$FAIL $(now)" >> $D/$N.results
