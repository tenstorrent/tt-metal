#!/bin/bash
# t388 chain b (detached on g15blx02): wait until blx01's broker has finished its own recovery (no broker
# op running and no device hold for two checks in a row), then submit one JIT-fill (spec $1) and wait
# for it to end. Writes T388B_DONE <rc> last.
set -eo pipefail
cd /home/smarton/fasth3/tt-metal
SPEC=${1:?spec}; D=tt-project/t388; L=$D/chainb.log
trap 'rc=$?; echo "$(date -u +%FT%TZ) T388B_DONE $rc" >> $L' EXIT
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
B1="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"
ok=0
for i in $(seq 120); do
  s=$($B1 "tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^QUEUED/p'" || true)
  if [ -n "$s" ] && ! echo "$s" | grep -qE 'broker|HELD|hold|fabric-check'; then ok=$((ok+1)); else ok=0; fi
  [ $ok -ge 2 ] && break; sleep 60
done
[ $ok -ge 2 ] || { log "broker not clear after 2 h"; exit 6; }
log "broker clear"
for i in $(seq 30); do
  rc=0; out=$(tt-project/t288/blx01-submit.sh $SPEC 2>&1) || rc=$?
  echo "$out" >> $L; [ $rc = 75 ] || break; sleep 120
done
[ $rc = 0 ] || { log "submit rc=$rc"; exit 5; }
id=$(echo "$out" | sed -n 's/^job=//p'); log "fill job $id submitted"
for i in $(seq 180); do
  st=$($B1 "tt-device-mcp status -j $id" 2>&1 | sed -n 's/^Status: *//p' | head -1 | tr A-Z a-z)
  case "$st" in running|queued|pending|"") sleep 30 ;; *) break ;; esac
done
log "fill job $id status: $st"
$B1 "tt-device-mcp status -j $id" >> $L 2>&1 || true
[ "$st" = completed ]
