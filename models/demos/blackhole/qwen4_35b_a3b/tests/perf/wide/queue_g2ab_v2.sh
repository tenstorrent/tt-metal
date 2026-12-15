#!/bin/bash
# queue_g2ab_v2.sh PID... : K-H g2_ab_v2.sh (D-740 follow-up: the G2 verify-offset A/B v2, idle-gap cells) from the h5 line with TREE = wt/qwen4_wide_g2b, started after every PID given has exited.  rc=3 (claim / load / preflight)
# is retried every 60 s up to MAXWAIT s (default 2400); any other rc stops (0 = done, 2 = a cell crashed, 5 = contaminated after the rerun).  NEW FILE: never edit it while it runs.
P=/home/ttuser/ssinghal/qwen4_program; H5=${H5:-/home/ttuser/ssinghal/wt/qwen4_wide_h5}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_g2b}
O=$P/demo_runs/g2ab2_$(date -u +%m%d_%H%MZ); mkdir -p "$O"; echo "$O" > $P/demo_runs/g2ab2.last
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$O/queue.out"; }
export KH_CACHE=${KH_CACHE:-$P/cache/b7-serving}
for w in "$@"; do while kill -0 "$w" 2>/dev/null; do sleep 15; done; done
say "g2ab2: waited pids '$*' gone"; t0=$(date +%s)
while :; do
  say "g2ab2: start ($($P/bin/watch_local.sh 2>&1 | tail -n1 | cut -c1-140))"
  TREE=$TREE bash $H5/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/g2_ab_v2.sh >> "$O/g2ab2.log" 2>&1; rc=$?; say "g2ab2: rc=$rc"
  [ $rc = 3 ] || exit $rc
  [ $(( $(date +%s) - t0 )) -gt ${MAXWAIT:-2400} ] && { say "g2ab2: giving up"; exit 3; }
  sleep 60
done
