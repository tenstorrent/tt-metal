#!/bin/bash
# queue_kh_rows_v1.sh PID... : kh_rows_window_v1.sh (D-761, ONE chip) started after every PID given has exited.  rc=3 (claim / preflight) is retried every 60 s up to MAXWAIT s (default 2400); rc=4 (CHIP_HOLD) and any other rc stop.  NEW FILE: never edit it while it runs.
P=/home/ttuser/ssinghal/qwen4_program; H=${H:-/home/ttuser/ssinghal/wt/qwen4_wide_h6}; O=$P/demo_runs/kh_rows_$(date -u +%m%d_%H%MZ); mkdir -p "$O"
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$O/queue.out"; }
[ -e "$P/CHIP_HOLD" ] && { say "kh-rows: CHIP_HOLD present: not queued"; exit 4; }
for w in "$@"; do while kill -0 "$w" 2>/dev/null; do sleep 15; done; done
say "kh-rows: waited pids '$*' gone"; t0=$(date +%s)
while :; do
  CHIP=${CHIP:-1} bash $H/models/demos/blackhole/qwen4_35b_a3b/tests/perf/qsa/kh_rows_window_v1.sh >> "$O/kh_rows.log" 2>&1; rc=$?; say "kh-rows: rc=$rc"
  [ $rc = 3 ] || exit $rc
  [ $(( $(date +%s) - t0 )) -gt ${MAXWAIT:-2400} ] && { say "kh-rows: giving up"; exit 3; }
  sleep 60
done
