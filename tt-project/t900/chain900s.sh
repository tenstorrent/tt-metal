#!/bin/bash
# t900 third chain on blx04 (chain900h.sh's loop for another set): run900.sh x243, seeds 2, 3 and 4 of the text cell's
# four arms (the spec's 5 seeds where a cell is in doubt: every Sol arm's audio is about 2 LU quieter than dense after
# the served export on seeds 0 and 1). One broker job at a time; a job out of time with progress kept (exit 7) is
# resubmitted, at most 3 jobs (17 clips: 2 expected). Then, once the first post900 has ended, a second post900.sh pass
# scores and measures what came after it (it skips what is done).
# Launch: ttp detach chain900s --idle-ok "waits on the blx04 broker, then on scoring places" -- bash tt-project/t900/chain900s.sh
# State: chain900s.state, results: chain900s.results, end marker: chain900s.done (0 = the cell is done)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t900; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain900s
export FH_URGENT_TASK=t900
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=900; CHAIN_SUBMIT_WAIT=40; CHAIN_PLAN=3
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
C=$R/out/f243_t2v_x
rows() { [ -f $C/results.jsonl ] && wc -l < $C/results.jsonl || echo 0; }
idle=0
for try in 1 2 3; do
  [ ! -e $C/done ] || break
  before=$(rows); rc=0; chain_job x.$try $D/blx04-submit.sh $D/spec-x.txt < /dev/null || rc=$?
  echo "x.$try job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc rows=$before->$(rows) box=blx04 $(now)" >> $D/$N.results
  [ -n "$CHAIN_JOB_ID" ] || { FAIL=1; break; }
  L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    echo "job $CHAIN_JOB_ID: device fault, stopped" > $D/$N.safety_stop
    ttp progress report failure --key t900-x-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
    FAIL=99; break
  fi
  ttp progress report result --key t900-x.$try "x.$try job $CHAIN_JOB_ID exit $CHAIN_JOB_EXIT: rows $before->$(rows)" || true
  [ "$CHAIN_JOB_EXIT" != 3 ] || { FAIL=1; break; }
  if [ "$(rows)" -le "$before" ] && [ "$CHAIN_JOB_EXIT" != 7 ] && [ "$CHAIN_JOB_EXIT" != 0 ]; then
    idle=$((idle + 1)); [ $idle -lt 2 ] || { FAIL=1; break; }; sleep 120
  fi
  sleep 45
done
[ -e $C/done ] || FAIL=${FAIL/#0/1}
echo "chain done fail=$FAIL $(now)" >> $D/$N.results
# The first post900 (run 3278's detached job) ends with chain900: wait for its end, then score what it left.
PRC=$P/state/runs/3278/post900.rc
n=0; until [ -e $PRC ]; do n=$((n + 1)); [ $n -le 360 ] || break; sleep 60; done
if [ -e $PRC ] && [ $FAIL != 99 ]; then
  rc=0; bash $D/post900.sh > $D/$N.post.log 2>&1 || rc=$?
  echo "second post900 pass rc=$rc $(now): $(cat $R/post.done 2>/dev/null)" >> $D/$N.results
else echo "no second post900 pass (first post900 ended: $([ -e $PRC ] && echo yes || echo no), fail=$FAIL) $(now)" >> $D/$N.results; fi
