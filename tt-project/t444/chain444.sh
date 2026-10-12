#!/bin/bash
# t444 driver (g15blx02), copied from t435/chain435.sh: submits t444/specs/<arm>.txt through t288/blx01-submit.sh for each arm in order
# (retries while another smarton job runs or the broker is unhealthy), waits for each job, copies run.log and
# the mp4s back to t444/out/<arm>/. A fill run that runs out of time or stalls gets one retry; a hung/dropped
# job too (the broker did not re-queue it). Writes t444/chain.log; last line T444_CHAIN_DONE <rc>.
set -eo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
D=tt-project/t444; L=$D/chain.log; mkdir -p $D/logs $D/out
trap 'rc=$?; echo "T444_CHAIN_DONE $rc $(date -u "+%F %T") UTC" >> $L' EXIT
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"; B=/var/tmp/fasth3/t444
log() { echo "[chain $(date -u '+%F %T')] $*" >> $L; }
run() {  # run <arm>; returns the job's T444_EXIT (99 when absent)
  local N=$1 J="" out rc st
  for _ in $(seq 360); do  # up to 6 h of retries
    set +e; out=$(tt-project/t288/blx01-submit.sh $D/specs/$N.txt 2>&1); rc=$?; set -e
    echo "$out" | tail -3 >> $L
    [ $rc = 0 ] && { J=$(echo "$out" | sed -n 's/^job=//p'); break; }
    sleep 60
  done
  [ -n "$J" ] || { log "$N: could not submit"; return 98; }
  log "$N: submitted blx01 job $J"
  for _ in $(seq 720); do  # up to 6 h queued behind other tenants
    st=$($SSH "tt-device-mcp status -j $J" 2>/dev/null | sed -n 's/^Status: *//p' | head -1) || st=
    case "$st" in ""|running*|queued*|pending*|started*) ;; *) break;; esac
    sleep 30
  done
  $SSH "tt-device-mcp status -j $J" >> $L 2>&1 || true
  mkdir -p $D/out/$N
  $SSH "cat $B/out_main_$N/run.log" > $D/logs/${N}_job$J.log 2>/dev/null || log "$N: no run.log"
  rsync -q g15blx01:$B/out_main_$N/'*.mp4' $D/out/$N/ 2>/dev/null || log "$N: no mp4"
  rc=$(sed -n 's/^T444_EXIT=//p' $D/logs/${N}_job$J.log 2>/dev/null | tail -1)
  log "$N: job $J status '$st' T444_EXIT=${rc:-none}"
  ttp note "t444: $N blx01 job $J status $st T444_EXIT=${rc:-none}" >/dev/null 2>&1 || true
  return ${rc:-99}
}
for N in "$@"; do
  set +e; run $N; rc=$?; set -e
  # Retry only time-outs, stalls and jobs with no exit line (hung/dropped); a real crash is not rerun.
  case $rc in 0) ;; 124|137|143|99) log "$N: rc $rc, one retry"; run $N;;
    *) grep -q T444_STALL $(ls -t $D/logs/${N}_job*.log | head -1) && { log "$N: stall, one retry"; run $N; } || log "$N: failed rc $rc, no retry";; esac
done
log "all done"
