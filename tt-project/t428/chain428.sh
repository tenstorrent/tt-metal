#!/bin/bash
# t428 driver (g15blx02): waits for the blx01 builds, then submits each job spec through t288/blx01-submit.sh
# (retries while another smarton job runs or the broker is unhealthy), one at a time, and copies each run.log back.
# Usage: chain428.sh <job> [<job>...], where a job is a spec name in t428/specs or setup:<stage>.
# Stops at the first failed job (a fill job that ran out of time gets one retry). Writes t428/chain.log;
# last line T428_CHAIN_DONE <rc>.
set -eo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
D=tt-project/t428; L=$D/chain.log; mkdir -p $D/logs
trap 'rc=$?; echo "T428_CHAIN_DONE $rc $(date -u "+%F %T") UTC" >> $L' EXIT
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"; B=/var/tmp/fasth3/t428
log() { echo "[chain $(date -u '+%F %T')] $*" >> $L; }
setup() {  # setup <stage>: start setup428.sh on blx01 (unless done), wait for its rc
  local S=$1 rc=""
  if ! $SSH "test -e $B/setup-$S.rc || test -e $B/setup-$S.log"; then
    $SSH -n "cd $B; setsid nohup bash $B/setup428.sh $S > $B/setup-$S.log 2>&1 < /dev/null &"
    log "started setup $S"
  fi
  for _ in $(seq 480); do  # up to 8 h
    rc=$($SSH "cat $B/setup-$S.rc 2>/dev/null" || true); [ -n "$rc" ] && break; sleep 60
  done
  $SSH "tail -5 $B/setup-$S.log" >> $L 2>&1 || true
  log "setup $S rc=${rc:-none}"; [ "$rc" = 0 ]
}
run() {  # run <spec name>; returns the job's T428_EXIT (99 when absent)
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
  $SSH "cat $B/out_*_$N/run.log" > $D/logs/${N}_job$J.log 2>/dev/null || log "$N: no run.log"
  rc=$(sed -n 's/^T428_EXIT=//p' $D/logs/${N}_job$J.log 2>/dev/null | tail -1)
  log "$N: job $J status '$st' T428_EXIT=${rc:-none}"
  ttp note "t428: $N blx01 job $J status $st T428_EXIT=${rc:-none}" >/dev/null 2>&1 || true
  return ${rc:-99}
}
for N in "$@"; do
  case $N in
    setup:*) setup ${N#setup:};;
    fill-*)  # job 892: the old set +e / if form exited 1 instead of retrying
      rc=0; run $N || rc=$?
      if [ $rc != 0 ]; then
        f=$(ls -t $D/logs/${N}_job*.log | head -1)
        if [ $rc = 124 ] || grep -q 'from pytest-timeout' "$f"; then log "$N: out of time (rc $rc), one retry"; run $N
        else exit $rc; fi
      fi;;
    *) run $N;;
  esac
done
log "all done"
