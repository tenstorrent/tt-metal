#!/bin/bash
# t288 chain (detached on g15blx02): for each blx01 spec in order (off, on-cache, on), wait until blx01's
# broker is clear (no broker op or hold for two checks in a row), submit it, wait for it to end. Stops at
# the first job that does not complete. Writes T288_DONE <rc> last to tt-project/t288/chain.log.
set -eo pipefail
cd /home/smarton/fasth3/tt-metal
D=tt-project/t288; L=$D/chain.log
trap 'rc=$?; echo "$(date -u +%FT%TZ) T288_DONE $rc" >> $L' EXIT
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
B1="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"
for spec in "$@"; do
  ok=0
  for i in $(seq 120); do
    s=$($B1 "tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^QUEUED/p'" || true)
    if [ -n "$s" ] && ! echo "$s" | grep -qE 'broker|HELD|hold|fabric-check'; then ok=$((ok+1)); else ok=0; fi
    [ $ok -ge 2 ] && break; sleep 60
  done
  [ $ok -ge 2 ] || { log "$spec: broker not clear after 2 h"; exit 6; }
  for i in $(seq 30); do
    rc=0; out=$($D/blx01-submit.sh $D/specs/blx01/$spec.txt 2>&1) || rc=$?
    echo "$out" >> $L; [ $rc = 75 ] || break; sleep 120
  done
  [ $rc = 0 ] || { log "$spec: submit rc=$rc"; exit 5; }
  id=$(echo "$out" | sed -n 's/^job=//p'); log "$spec: job $id submitted"
  for i in $(seq 240); do
    st=$($B1 "tt-device-mcp status -j $id" 2>&1 | sed -n 's/^Status: *//p' | head -1 | tr A-Z a-z)
    case "$st" in running|queued|pending|"") sleep 30 ;; *) break ;; esac
  done
  log "$spec: job $id status: $st"
  $B1 "tt-device-mcp status -j $id" >> $L 2>&1 || true
  [ "$st" = completed ] || exit 7
done
