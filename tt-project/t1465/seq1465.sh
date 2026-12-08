#!/bin/bash
# task 1465: after chain s41 ends, run the task's other chains one at a time, so at most one job of ours is in blx04's
# line. Detached: ttp detach seq1465 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1465/seq1465.sh
# A chain that is done (its .done reads 0) is skipped, so a relaunch after a reboot goes on where it was.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1465
export PORT_SHA=ddc859a8060ce242068819d82414155ab47a401f
log() { echo "[seq] $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') $*" >> $D/seq1465.log; }
n=0; while [ ! -e $D/s41.done ] && [ $n -lt 1440 ]; do n=$((n + 1)); sleep 30; done
[ -e $D/s41.done ] || { log "s41 not done after 12 h: nothing more submitted"; exit 3; }
log "s41 done rc=$(cat $D/s41.done)"
while read -r name label plan; do
  [ -n "$name" ] || continue
  if ls $D/*.safety_stop > /dev/null 2>&1; then log "a device-fault stop is on record: nothing more submitted"; exit 4; fi
  if [ "$(cat $D/$name.done 2>/dev/null)" = 0 ]; then log "$name already done"; continue; fi
  log "$name ($label) starts"
  bash $D/chain1465.sh $name $label "$plan" - 2 < /dev/null >> $D/seq1465.log 2>&1
  rc=$(cat $D/$name.done 2>/dev/null || echo none)
  log "$name ended rc=$rc: $(tail -1 $D/$name.results 2>/dev/null | cut -c1-200)"
  case $rc in 99 | 17) log "stop (device fault or the task's job cap)"; exit 5 ;; esac
done <<'PLANS'
s42 flashs42 wmos-n243-f4-t-s44,mos-n243-f4-t-s44,mos-n243-f4-t-s42,mos-n243-f4-t-s43,wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s42,mos-n243-f6-t-s43
o61 flasho61 wmos-n243-f6-t-s42,mos-n243-f6-t-s42,mos-n243-f6-t-s43
m1 flashm1 hex4s-n243-f8-e-s44,hex4s-n107-f8-e-s44,hostmix,hex4s-n243-f8-e-s44-hm,hex4s-n107-f8-e-s44-hm
PLANS
log "all chains ended"
