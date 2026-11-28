#!/bin/bash
# t946 chain on blx04 (from t900's chain900s.sh): run946.sh, seeds 2, 3 and 4 of the 10 s text cell: dense, sol10np,
# then sol22. One broker job at a time; a job out of time with progress kept (exit 7) is resubmitted while dense or
# sol10np still lack a clip, at most 3 jobs (13 clips: 1 expected, 2 if the cold kernel cache eats the first).
# No job is submitted only for sol22 (speed only). Then post946.sh (CPU only).
# Launch: ttp detach chain946 --idle-ok "waits on the blx04 broker, then on scoring places" -- bash tt-project/t946/chain946.sh
# State: chain946.state, results: chain946.results, end marker: chain946.done (0 = dense and sol10np have their clips)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t946; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain946
export FH_URGENT_TASK=t946
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=900; CHAIN_SUBMIT_WAIT=40; CHAIN_PLAN=3
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
C=$R/out/f243_t2v
rows() { [ -f $C/results.jsonl ] && wc -l < $C/results.jsonl || echo 0; }
have() { ls $C/dense_s[234].mp4 $C/sol10np_s[234].mp4 2>/dev/null | wc -l; }  # 6: the landing's clips are there
idle=0
for try in 1 2 3; do
  [ ! -e $C/done ] && [ "$(have)" -lt 6 ] || break
  before=$(rows); rc=0; chain_job x.$try $D/blx04-submit.sh $D/spec-x.txt < /dev/null || rc=$?
  echo "x.$try job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc rows=$before->$(rows) box=blx04 $(now)" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || { FAIL=1; break; }
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    echo "job $CHAIN_JOB_ID: device fault, stopped" > $D/$N.safety_stop
    ttp progress report failure --key t946-x-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; break
  fi
  ttp progress report result --key t946-x.$try "x.$try job $CHAIN_JOB_ID exit $CHAIN_JOB_EXIT: rows $before->$(rows)" || true
  [ "$CHAIN_JOB_EXIT" != 3 ] || { FAIL=1; break; }
  if [ "$(rows)" -le "$before" ] && [ "$CHAIN_JOB_EXIT" != 7 ] && [ "$CHAIN_JOB_EXIT" != 0 ]; then
    idle=$((idle + 1)); [ $idle -lt 2 ] || { FAIL=1; break; }; sleep 120
  fi
  sleep 45
done
[ "$(have)" -ge 6 ] || FAIL=${FAIL/#0/1}
echo "chain done fail=$FAIL clips dense+sol10np $(have)/6 sol22 $(ls $C/sol22_s[234].mp4 2>/dev/null | wc -l)/3 $(now)" >> $D/$N.results
if [ $FAIL = 0 ]; then
  rc=0; bash $D/post946.sh > $D/$N.post.log 2>&1 || rc=$?
  echo "post946 rc=$rc $(now): $(cat $R/post.done 2>/dev/null)" >> $D/$N.results
fi
