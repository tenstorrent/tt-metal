#!/bin/bash
# t336 driver on g15blx02: wait for the cold build, rebuild incrementally (C++ edits came after it started),
# then ONE broker job: the depth-to-space fold A/B (tmp/t336/run_ab.sh, both arms, 5-seed md5 gate).
# Marker: $V/DRIVER.done holds "<exit code> <reason>". Health logic copied from tmp/t158/driver.sh.
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t336
RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/1310
V=/home/smarton/fasth3/tt-metal/tt-project/data/g15/t336-driver; mkdir -p $V
SL=/var/log/tt-device-broker/server.log; D=$V/driver.log; BOOT0=$(uptime -s)
log() { echo "$(date -u '+%F %T') $*" >> $D; }
done_() { log "T336_DRIVER_DONE $1 $2"; echo "$1 $2" > $V/DRIVER.done; exit 0; }
now() { date -u '+%F %T'; }
OKRE=': OK|device healthy; no reset needed|heartbeat: HEALTHY'
BADRE='[|] ERROR [|]|ESCALATE|RECOVER'
errors_since() { awk -v s="$1" 'substr($0,1,19) > s && /\| ERROR \|/' $SL; }
gate_fail_since() { awk -v s="$1" -v ok="$OKRE" -v bad="$BADRE" 'substr($0,1,19) > s && ($0 ~ bad || (/HEALTH-GATE/ && $0 !~ ok))' $SL; }
health() {
  systemctl is-active -q tt-device-broker || { log "health: broker inactive"; return 1; }
  st=$(tt-device-mcp status 1 2>&1) || { log "health: status failed"; return 1; }
  echo "$st" | sed -n '/^RUNNING/,/^QUEUED/p' | grep -qiE '🔧|health-gate|fabric-check|recover|upgrade|bridge-reset|power-cycle' && { log "health: broker gate/recovery running"; return 1; }
  last=$(grep -E "HEALTH-GATE|$OKRE|ESCALATE|RECOVER|[|] ERROR [|]" $SL | tail -1)
  if echo "$last" | grep -qE "$OKRE" && ! echo "$last" | grep -qE "$BADRE"; then return 0; fi
  log "health: last event not healthy: ${last:0:200}"; return 1
}
wait_ready() {
  for i in $(seq 240); do
    health || { sleep 60; continue; }
    active=$(tt-device-mcp status 1 2>&1 | sed -n "/^RUNNING/,/^RECENT/p" | grep -w smarton)
    [ -n "$active" ] && { log "busy: $active"; sleep 60; continue; }
    return 0
  done
  done_ 8 "broker never healthy or free"
}
log "start boot=$BOOT0"
if [ -z "$SKIP_BUILD" ]; then
  while [ ! -s $RUN/t336-build.rc ]; do sleep 30; done
  log "cold build rc=$(cat $RUN/t336-build.rc)"
  (cd $W && source /home/smarton/fasth3/tt-metal/python_env/bin/activate && ./build_metal.sh) > $V/rebuild.log 2>&1 \
    || done_ 3 "incremental build failed (see $V/rebuild.log)"
  log "rebuild ok"
fi
/home/smarton/fasth3/tt-metal/tt-project/harness/templates/device-lint.sh g15blx02 --workdir $W --env $W/tmp/t336/env.yaml \
  --timeout 600 t336 bash $W/tmp/t336/run_ab.sh >> $D 2>&1 || done_ 4 "device-lint refused"
wait_ready
T0=$(now)
out=$(cd $W && tt-device-mcp run-bg "bash tmp/t336/run_ab.sh" -w "$W" -e tmp/t336/env.yaml -t 600 2>&1); src=$?
log "submit rc=$src: $(echo "$out" | tr '\n' ' ' | cut -c1-300)"
[ $src = 0 ] || done_ 7 "submit failed"
JOB=$(echo "$out" | grep -oE '[0-9]+' | tail -1); echo $JOB > $V/job_id; log "JOB=$JOB"
while :; do
  ST=$(tt-device-mcp status -j $JOB 2>&1)
  echo "$ST" | grep -qiE "^Status: *(running|queued|pending)" || break
  [ "$(uptime -s)" = "$BOOT0" ] || done_ 9 "host reboot during job $JOB"
  sleep 30
done
log "job $JOB: $(echo "$ST" | grep -iE '^(Status|Exit)' | tr '\n' ' ')"
sleep 90
awk -v s="$T0" 'substr($0,1,19) >= s' $SL > $V/broker_slice_$JOB.log 2>/dev/null
e=$(errors_since "$T0"; gate_fail_since "$T0")
[ -n "$e" ] && { echo "$e" > $V/drop_evidence_$JOB.log; done_ 9 "drop/error during or after job $JOB"; }
echo "$ST" | grep -qiE "^Status: *completed" && echo "$ST" | grep -qiE "^Exit: *0" && done_ 0 "job $JOB completed"
done_ 6 "job $JOB not completed cleanly"
