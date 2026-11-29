#!/bin/bash
# t999 chain on blx04 (from t974's chain974.sh): run999.sh <commit> (spec.txt beside this script) as one broker job; a
# job out of time with clips recorded (exit 7) is resubmitted, at most 3 jobs (one expected: more when a user's job
# preempts ours). Then post999.py writes the read-out (CPU only).
# Launch: ttp detach chain999 --idle-ok "waits on the blx04 broker" -- bash tt-project/t999/chain999.sh
# State: chain999.state, results: chain999.results, end marker: chain999.done (0 = every cell is done)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t999; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain999
export FH_URGENT_TASK=t999
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=900; CHAIN_SUBMIT_WAIT=40; CHAIN_PLAN=2
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
rows() { { cat $R/out/f*/results.jsonl 2>/dev/null || true; } | wc -l; }
ended() { [ -e $R/out/all.done ]; }
idle=0
for try in 1 2 3; do
  ! ended || break
  before=$(rows); rc=0; chain_job run.$try $D/blx04-submit.sh $D/spec.txt < /dev/null || rc=$?
  echo "run.$try job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc rows=$before->$(rows) box=blx04 $(now)" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || { FAIL=1; break; }
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    echo "job $CHAIN_JOB_ID: device fault, stopped" > $D/$N.safety_stop
    ttp progress report failure --key t999-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; break
  fi
  ttp progress report result --key t999-run.$try "run.$try job $CHAIN_JOB_ID exit $CHAIN_JOB_EXIT: rows $before->$(rows)" || true
  [ "$CHAIN_JOB_EXIT" != 3 ] || { FAIL=1; break; }
  if [ "$(rows)" -le "$before" ] && [ "$CHAIN_JOB_EXIT" != 7 ] && [ "$CHAIN_JOB_EXIT" != 0 ]; then
    idle=$((idle + 1)); [ $idle -lt 2 ] || { FAIL=1; break; }; sleep 120
  fi
  sleep 45
done
if ended; then
  echo "clips done $(now)" >> $D/$N.results
else
  FAIL=${FAIL/#0/1}; echo "clips NOT done fail=$FAIL $(now)" >> $D/$N.results
fi
rc=0; $P/../python_env/bin/python -I $D/post999.py > $R/post.txt 2> $D/$N.post.log || rc=$?
echo "post999 rc=$rc $(now)" >> $D/$N.results
echo "chain done fail=$FAIL $(now)" >> $D/$N.results
