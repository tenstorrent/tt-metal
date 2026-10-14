#!/bin/bash
# t512 driver (g15blx02): builds PR 60209 head + the two t509 code commits on blx01 (setup512.sh, no device), then runs
# the standard LTX-2.3 e2e once through blx01's broker (blx01-submit.sh waits for its health check; one retry when
# the cold JIT runs out of time) and copies run.log back. Reboot-resumable (chainlib state). Marker: chain512.done (rc).
# Launch: ttp detach --resumable t512-chain -- bash <this file>
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain512.done; rm -f "$M"
CHAIN_STATE=$D/chain512.state; CHAIN_LOG=$D/chain512.log
CHAIN_SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"
SUB=/home/smarton/fasth3/tt-metal/tt-project/t288/blx01-submit.sh
B=/var/tmp/fasth3/t512
trap 'echo $? > "$M"' EXIT
log() { echo "[chain512 $(date -u '+%F %T')] $*" >> "$CHAIN_LOG"; }
mkdir -p $D/logs
if ! $CHAIN_SSH "test -e $B/setup.rc && [ \$(cat $B/setup.rc) = 0 ]"; then
  $CHAIN_SSH "mkdir -p $B" && tar -C $D/blx01 -cf - . | $CHAIN_SSH "tar -C $B -xf -"
  $CHAIN_SSH -n "cd $B; rm -f setup.rc; setsid nohup bash $B/setup512.sh > $B/setup.log 2>&1 < /dev/null &"
  log "started setup"
  rc=""
  for _ in $(seq 120); do  # up to 2 h
    rc=$($CHAIN_SSH "cat $B/setup.rc 2>/dev/null" || true); [ -n "$rc" ] && break; sleep 60
  done
  $CHAIN_SSH "tail -5 $B/setup.log" >> "$CHAIN_LOG" 2>&1 || true
  log "setup rc=${rc:-none}"; [ "$rc" = 0 ]
fi
for t in 1 2; do
  set +e; chain_job e2e.$t $SUB $D/spec_e2e.txt; jr=$?; set -e
  $CHAIN_SSH "cat $B/out_e2e/run.log" > $D/logs/e2e_job$CHAIN_JOB_ID.log 2>/dev/null || log "no run.log for job $CHAIN_JOB_ID"
  ex=$(sed -n 's/^T512_EXIT=//p' $D/logs/e2e_job$CHAIN_JOB_ID.log 2>/dev/null | tail -1)
  log "e2e.$t job $CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT T512_EXIT=${ex:-none} chain_job=$jr"
  ttp note "t512: e2e.$t blx01 job $CHAIN_JOB_ID ${CHAIN_JOB_STATUS} T512_EXIT=${ex:-none}" >/dev/null 2>&1 || true
  [ "$jr" = 0 ] && break
  # retry a cold-JIT timeout or a broker device-recovery kill (chip drop); a second drop in a row ends it (charter)
  [ "$CHAIN_JOB_STATUS" = killed ] && continue
  grep -qE 'Timeout|T512_EXIT=124' $D/logs/e2e_job$CHAIN_JOB_ID.log 2>/dev/null || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
