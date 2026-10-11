#!/bin/bash
# t388 chain (runs detached on g15blx02): wait for the throttled blx03->blx01 copy to finish and verify,
# then submit the t288 JIT-fill to blx01's broker and wait for it to end. Writes T388_CHAIN_DONE <rc> last.
set -eo pipefail
cd /home/smarton/fasth3/tt-metal
D=tt-project/t388; L=$D/chain.log
trap 'rc=$?; echo "$(date -u +%FT%TZ) T388_CHAIN_DONE $rc" >> $L' EXIT
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
B3="ssh -o BatchMode=yes -o ConnectTimeout=20 g14blx03"
B1="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"
# Copy: at 100 MB/s the ~38 GB left takes about 7 min; give up after 40 min.
for i in $(seq 80); do
  m=$($B3 "grep T388_DRIVER_DONE /var/tmp/fasth3/t388/driver2.log" || true)
  [ -n "$m" ] && break; sleep 30
done
log "copy: ${m:-no marker after 40 min}"
$B3 "grep -E 'verify|after' /var/tmp/fasth3/t388/driver2.log" >> $L || true
[ "${m##* }" = 0 ] || { log "copy failed"; exit 4; }
# Fill: blx01-submit.sh refuses (75) while another smarton job runs there; retry for up to 60 min.
for i in $(seq 30); do
  rc=0; out=$(tt-project/t288/blx01-submit.sh tt-project/t288/specs/blx01/fill.txt 2>&1) || rc=$?
  echo "$out" >> $L; [ $rc = 75 ] || break; sleep 120
done
[ $rc = 0 ] || { log "submit rc=$rc"; exit 5; }
id=$(echo "$out" | sed -n 's/^job=//p'); log "fill job $id submitted"
# The job's own -t is 600 s; allow 90 min for queueing behind other tenants.
for i in $(seq 180); do
  st=$($B1 "tt-device-mcp status -j $id" 2>&1 | sed -n 's/^Status: *//p' | head -1 | tr A-Z a-z)
  case "$st" in running|queued|pending|"") sleep 30 ;; *) break ;; esac
done
log "fill job $id status: $st"
$B1 "tt-device-mcp status -j $id" >> $L 2>&1 || true
[ "$st" = completed ]
