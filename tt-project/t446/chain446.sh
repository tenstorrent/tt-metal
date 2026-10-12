#!/bin/bash
# t446 driver (g15blx02): starts the blx01 build, then submits each job spec through t288/blx01-submit.sh (retries
# while another smarton job runs or the broker is unhealthy), one at a time, copies each run.log back, and finally
# runs cmp446.py on blx01 (CPU, ionice -c3 nice) and copies its table and stills back.
# Usage: chain446.sh <step>...; steps: setup, fill (one retry when out of time), off, on, cmp.
# Stops at the first failed step. Writes t446/chain.log; last line T446_CHAIN_DONE <rc>.
set -eo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
D=tt-project/t446; L=$D/chain.log; mkdir -p $D/logs $D/out
trap 'rc=$?; echo "T446_CHAIN_DONE $rc $(date -u "+%F %T") UTC" >> $L' EXIT
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 g15blx01"; B=/var/tmp/fasth3/t446
log() { echo "[chain $(date -u '+%F %T')] $*" >> $L; }
setup() {
  local rc=""
  if ! $SSH "test -e $B/setup.rc || test -e $B/setup.log"; then
    $SSH -n "cd $B; setsid nohup bash $B/setup446.sh > $B/setup.log 2>&1 < /dev/null &"
    log "started setup"
  fi
  for _ in $(seq 240); do  # up to 4 h
    rc=$($SSH "cat $B/setup.rc 2>/dev/null" || true); [ -n "$rc" ] && break; sleep 60
  done
  $SSH "tail -5 $B/setup.log" >> $L 2>&1 || true
  log "setup rc=${rc:-none}"; [ "$rc" = 0 ]
}
run() {  # run <spec name>; returns the job's T446_EXIT (99 when absent)
  local N=$1 J="" out rc st
  for _ in $(seq 360); do  # up to 6 h of retries
    set +e; out=$(tt-project/t288/blx01-submit.sh $D/specs/$N.txt 2>&1); rc=$?; set -e
    echo "$out" | tail -3 >> $L
    [ $rc = 0 ] && { J=$(echo "$out" | sed -n 's/^job=//p'); break; }
    sleep 60
  done
  [ -n "$J" ] || { log "$N: could not submit"; return 98; }
  log "$N: submitted blx01 job $J"
  ttp note "t446: $N submitted as blx01 job $J" >/dev/null 2>&1 || true
  for _ in $(seq 720); do  # up to 6 h queued behind other tenants
    st=$($SSH "tt-device-mcp status -j $J" 2>/dev/null | sed -n 's/^Status: *//p' | head -1) || st=
    case "$st" in ""|running*|queued*|pending*|started*) ;; *) break;; esac
    sleep 30
  done
  $SSH "tt-device-mcp status -j $J" >> $L 2>&1 || true
  $SSH "cat $B/out_$N/run.log" > $D/logs/${N}_job$J.log 2>/dev/null || log "$N: no run.log"
  rc=$(sed -n 's/^T446_EXIT=//p' $D/logs/${N}_job$J.log 2>/dev/null | tail -1)
  log "$N: job $J status '$st' T446_EXIT=${rc:-none}"
  ttp note "t446: $N blx01 job $J status $st T446_EXIT=${rc:-none}" >/dev/null 2>&1 || true
  return ${rc:-99}
}
cmp() {
  $SSH "cd $B && source /var/tmp/fasth3/t48/python_env/bin/activate && ionice -c3 nice -n 15 python -I $B/cmp446.py $B/out_off $B/out_on $B/stills" \
    > $D/out/cmp.txt 2>&1
  scp -q -o BatchMode=yes "g15blx01:$B/stills/*.png" $D/out/
  log "cmp done: $(tail -1 $D/out/cmp.txt)"; grep -q T446_CMP_DONE $D/out/cmp.txt
}
for N in "$@"; do
  case $N in
    setup) setup;;
    cmp) cmp;;
    fill)
      rc=0; run fill || rc=$?
      if [ $rc != 0 ]; then
        f=$(ls -t $D/logs/fill_job*.log | head -1)
        if [ $rc = 124 ] || grep -q 'from pytest-timeout' "$f"; then log "fill: out of time (rc $rc), one retry"; run fill
        else exit $rc; fi
      fi;;
    *) run $N;;
  esac
done
log "all done"
