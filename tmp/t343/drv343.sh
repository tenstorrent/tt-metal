#!/bin/bash
# t343 driver on blx01: waits for setup343.sh (both builds) and the end of the trays quiet window (11:45 UTC, +5 min),
# then runs the main arm, then the PR arm, one broker job each (-t 570), submitted only when the broker has no
# hold/health/reset/upgrade/fabric-check job and no other smarton job. An arm without T343_EXIT=0 is rerun once
# (drop, or a cold-JIT pytest timeout). Logs copied to t343/run_<arm>_job<id>.log. Marker: t343/drv343.done.
set -o pipefail
F=/var/tmp/fasth3; D=$F/t343; M=$D/drv343.done; L=$M.log
trap 'rc=$?; echo "exit=$rc $(date -u +%T)" >> $L; [ -e $M ] || echo "DRIVER_EXIT rc=$rc" > $M' EXIT
log() { echo "$(date -u '+%F %T') $*" >> $L; }
rm -f $M
for i in $(seq 1 720); do [ -e $D/setup.rc ] && break; sleep 30; done
[ "$(cat $D/setup.rc 2>/dev/null)" = 0 ] || { log "setup.rc=$(cat $D/setup.rc 2>/dev/null)"; echo "SETUP_FAILED" > $M; exit 1; }
log "setup ok"
while [ "$(date -u +%s)" -lt "$(date -u -d '2026-10-10 11:50:00' +%s)" ]; do sleep 60; done
st() { tt-device-mcp status -j $1 2>&1 | awk '/^Status:/{print $2}'; }
waitjob() { for i in $(seq 1 120); do s=$(st $1); case $s in running|queued|pending|"") sleep 30;; *) echo $s; return;; esac; done; echo stillrunning; }
submit() {
  for i in $(seq 1 720); do
    out=$(tt-device-mcp status 2>&1)
    run=$(echo "$out" | sed -n '/^RUNNING/,/^QUEUED/p'); q=$(echo "$out" | sed -n '/^QUEUED/,/^RECENT/p')
    if echo "$out" | grep -qi upgrade || echo "$run$q" | grep -qiE 'hold|health|reset|fabric-check|smarton'; then sleep 30; continue; fi
    sub=$(tt-device-mcp run-bg "bash $D/run343.sh $1" -w $D -e $D/env.yaml -t 570 2>&1)
    echo "$sub" >> $L; echo "$sub" | grep -oE 'Job [0-9]+' | head -1 | grep -oE '[0-9]+'; return
  done
}
declare -A RES
for A in main pr; do
  for att in 1 2; do
    J=$(submit $A)
    [ -n "$J" ] || { RES[$A]="notsubmitted"; break; }
    log "arm=$A attempt=$att job=$J"
    s=$(waitjob $J); log "arm=$A job=$J status=$s"
    cp $D/out_$A/run.log $D/run_${A}_job$J.log 2>/dev/null
    log "arm=$A job=$J clamp_warnings=$(grep -c 'AICLK failed to settle' $D/out_$A/run.log 2>/dev/null)"
    sleep 10; log "arm=$A job=$J leftover: $(ps -u $(id -u) -o pid=,pgid=,args= | grep -E 'pytest|run343' | grep -v grep | tr '\n' ';')"
    RES[$A]="job=$J status=$s"
    grep -q '^T343_EXIT=0' $D/out_$A/run.log 2>/dev/null && break
    log "arm=$A job=$J not passed (status=$s, $(grep '^T343_EXIT' $D/out_$A/run.log 2>/dev/null)); rerun once"
    sleep 120
  done
done
echo "DONE main:${RES[main]} pr:${RES[pr]}" > $M
