#!/bin/bash
# t408 chain (detached on g15blx02): per duration, a JIT-fill job then a timed job on blx01, one job at a time
# through tt-project/t288/blx01-submit.sh. Each job gets 2 tries (the second after the broker is clear).
# The timed job's broker timeout is the JIT job's measured process wall +50% (at most 600 s).
# Writes T408_DONE <rc> last to $D/chain.log.
set -eo pipefail
cd /home/smarton/fasth3/tt-metal
S=${T408_SPECS:?dir of spec files}; D=${T408_STATE:?state dir}; L=$D/chain.log
mkdir -p $D/specs
trap 'rc=$?; echo "$(date -u +%FT%TZ) T408_DONE $rc" >> $L' EXIT
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
B1="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"
wait_clear() {
  local ok=0 i s
  for i in $(seq 120); do
    s=$($B1 "tt-device-mcp status 2>&1 | sed -n '/^RUNNING/,/^QUEUED/p'" || true)
    if [ -n "$s" ] && ! echo "$s" | grep -qE 'broker|HELD|hold|fabric-check'; then ok=$((ok+1)); else ok=0; fi
    [ $ok -ge 2 ] && return 0; sleep 60
  done
  return 1
}
attempt() {
  local spec=$1 out rc id st i
  wait_clear || { echo not-clear; return; }
  for i in $(seq 45); do
    rc=0; out=$(tt-project/t288/blx01-submit.sh $spec 2>&1) || rc=$?
    echo "$out" >> $L; [ $rc = 75 ] || break; sleep 120
  done
  [ $rc = 0 ] || { echo "submit-rc$rc"; return; }
  id=$(echo "$out" | sed -n 's/^job=//p'); log "$(basename $spec): job $id submitted"
  for i in $(seq 240); do
    st=$($B1 "tt-device-mcp status -j $id" 2>&1 | sed -n 's/^Status: *//p' | head -1 | tr A-Z a-z)
    case "$st" in running|queued|pending|"") sleep 30 ;; *) break ;; esac
  done
  $B1 "tt-device-mcp status -j $id" >> $L 2>&1 || true
  log "$(basename $spec): job $id status: $st"
  echo "$st"
}
run_spec() {
  local spec=$1 tag=$2 st try
  for try in 1 2; do
    st=$(attempt $spec | tail -1)
    [ "$st" = completed ] && { log "$tag: completed"; return 0; }
    log "$tag: try $try ended '$st'"
    $B1 "tail -20 /var/tmp/fasth3/t408/out_$tag/run.log" >> $L 2>&1 || true
  done
  log "$tag: FAILED after 2 tries"; return 1
}
for dur in ${T408_DURS:-10 6}; do
  wall=""
  if run_spec $S/jit$dur.txt jit$dur; then
    wall=$($B1 "sed -n 's/^\[t408\] process wall \([0-9]*\) s/\1/p' /var/tmp/fasth3/t408/out_jit$dur/run.log | tail -1" || true)
  fi
  to=600; [ -n "$wall" ] && to=$(( (wall * 3 + 1) / 2 )); [ $to -le 600 ] || to=600; [ $to -ge 240 ] || to=240
  sed -e "s/^TIMEOUT=.*/TIMEOUT=$to/" -e "s/T408_PY_TIMEOUT=[0-9]*/T408_PY_TIMEOUT=$((to - 30))/" $S/t$dur.txt > $D/specs/t$dur.txt
  log "t$dur: jit wall '${wall}' s, timed job -t $to"
  run_spec $D/specs/t$dur.txt t$dur || true
done
