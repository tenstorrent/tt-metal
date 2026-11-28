#!/bin/bash
# t972 chain on blx04 (from t946's chain946.sh): run972.sh 158, then run972.sh 243. One broker job at a time, one
# clip length a job; a job out of time with clips kept (exit 7) is resubmitted, at most 5 jobs a length (14 clips a
# length: 1 or 2 jobs expected, more when the kernel cache is cold for these shapes or a user's job preempts ours).
# After each length post972.sh <frames> (CPU only: export as served, loudness, look images, scoring lists).
# Launch: ttp detach chain972 --idle-ok "waits on the blx04 broker, then on scoring places" -- bash tt-project/t972/chain972.sh
# State: chain972.state, results: chain972.results, end marker: chain972.done (0 = every cell has its clips)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t972; P=/home/smarton/fasth3/tt-metal/tt-project
N=chain972
export FH_URGENT_TASK=t972
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=900; CHAIN_SUBMIT_WAIT=40; CHAIN_PLAN=4
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
for F in ${T972_LENGTHS:-158 243}; do
  rows() { { cat $R/out/f${F}_*/results.jsonl 2>/dev/null || true; } | wc -l; }
  ended() { [ -e $R/out/f${F}_ref/done ] && [ -e $R/out/f${F}_t2v/done ]; }
  idle=0
  for try in 1 2 3 4 5; do
    ! ended || break
    before=$(rows); rc=0; chain_job f$F.$try $D/blx04-submit.sh $D/spec-$F.txt < /dev/null || rc=$?
    echo "f$F.$try job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc rows=$before->$(rows) box=blx04 $(now)" >> $D/$N.results
    [ -n "$CHAIN_JOB_ID" ] || { FAIL=1; break 2; }
    L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
      echo "job $CHAIN_JOB_ID: device fault, stopped" > $D/$N.safety_stop
      ttp progress report failure --key t972-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; break 2
    fi
    ttp progress report result --key t972-f$F.$try "f$F.$try job $CHAIN_JOB_ID exit $CHAIN_JOB_EXIT: rows $before->$(rows)" || true
    [ "$CHAIN_JOB_EXIT" != 3 ] || { FAIL=1; break 2; }
    if [ "$(rows)" -le "$before" ] && [ "$CHAIN_JOB_EXIT" != 7 ] && [ "$CHAIN_JOB_EXIT" != 0 ]; then
      idle=$((idle + 1)); [ $idle -lt 2 ] || { FAIL=1; break; }; sleep 120
    fi
    sleep 45
  done
  if ended; then
    echo "f$F clips done $(now)" >> $D/$N.results
    if [ -e $D/post972.sh ]; then
      rc=0; bash $D/post972.sh $F > $D/$N.post$F.log 2>&1 || rc=$?
      echo "post972 $F rc=$rc $(now)" >> $D/$N.results
    fi
  else
    FAIL=${FAIL/#0/1}; echo "f$F clips NOT done fail=$FAIL $(now)" >> $D/$N.results
  fi
done
echo "chain done fail=$FAIL $(now)" >> $D/$N.results
