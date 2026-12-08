#!/bin/bash
# task 1509: the three arms of the Flash text-request question, one chain (one job in blx04's line) at a time, O2 first (the arm
# whose padded ladder has not run on the device yet), then O, then S. Nothing is submitted before 06:25 PST 12-08 (the
# coordinator's update of 05:50 PST: the device line is the chat agent's until then). A chain that is done (.done reads 0) is skipped.
# Detached: ttp detach seq1509 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1509/seq1509.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1509
export PORT_SHA=297e7379abb5fa9e4d31004895664834fcf8151a
log() { echo "[seq] $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') $*" >> $D/seq1509.log; }
START=$(TZ=America/Los_Angeles date -d "2026-12-08 06:25" +%s)
while [ "$(date +%s)" -lt $START ]; do sleep 20; done
while read -r name label plan opt; do
  [ -n "$name" ] || continue
  if ls $D/*.safety_stop > /dev/null 2>&1; then log "a device-fault stop is on record: nothing more submitted"; exit 4; fi
  if [ "$(cat $D/$name.done 2>/dev/null)" = 0 ]; then log "$name already done"; continue; fi
  log "$name ($label) starts"
  bash $D/chain1509.sh $name $label "$plan" "$opt" 2 < /dev/null >> $D/seq1509.log 2>&1
  rc=$(cat $D/$name.done 2>/dev/null || echo none)
  log "$name ended rc=$rc: $(tail -1 $D/$name.results 2>/dev/null | cut -c1-200)"
  case $rc in 99 | 17) log "stop (device fault or the task's job cap)"; exit 5 ;; esac
done <<'PLANS'
o251 flasho251 wmos-n243-f6-t-s45,mos-n243-f6-t-s45,mos-n243-f6-t-s46,mos-n243-f6-t-s42 mos-n243-f6-t-s43,mos-n243-f6-t-s44
o51 flasho51 wmos-n243-f6-t-s45,mos-n243-f6-t-s45,mos-n243-f6-t-s46 -
s51 flashs51 wmos-n243-f6-t-s45,mos-n243-f6-t-s45,mos-n243-f6-t-s46 -
PLANS
log "all chains ended"
