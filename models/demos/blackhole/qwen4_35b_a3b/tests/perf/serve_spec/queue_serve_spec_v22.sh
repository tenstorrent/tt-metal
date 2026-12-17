#!/bin/bash
# queue_serve_spec_v22.sh = v20 copy (v20 frozen) that runs window v22 by default (interleave spec).
# queue_serve_spec_v20.sh = v16 copy that runs window v20 (v16: v14 copy that runs window v16 by default.
# queue_serve_spec_v14.sh = v13 copy that runs window v14 by default (D-792).
# queue_serve_spec_v13.sh boot|eval [PID...] (K-S, KS_B8_B16_SERVE.md, D-759; v1 stays; env SB=4|8|16 REQUIRED): serve_spec_boot_window_v2.sh / serve_spec_eval_window_v2.sh of the tree this script lives in, started after every PID given has exited.  rc=3 (claim / load / preflight) is
# retried every 60 s up to MAXWAIT s (default 2400); every other rc stops (4 = CHIP_HOLD, 1 = a gate failed, 2 = boot failed, 9 = hang: none retried).  NEW FILE: never edit it while it runs.  Does NOT run anything on its own initiative: the
# coordinator starts it (after K-A's accuracy verdict and the drafter v6 chain; never while $P/CHIP_HOLD exists).  env passes through to the window.
#   SB=8 nohup bash queue_serve_spec_v13.sh boot $(pgrep -f <the window ahead>) > /dev/null 2>&1 &
: ${SB:?SB=4|8|16}; case $SB in 4|8|16) ;; *) echo "SB=4|8|16"; exit 8;; esac
W=${1:?boot|eval}; shift; case $W in boot|eval) ;; *) echo "boot|eval"; exit 8;; esac
P=${P:-/home/ttuser/ssinghal/qwen4_program}; HERE=$(cd "$(dirname "$0")" && pwd)
O=$P/demo_runs/serve_spec_${W}_b${SB}_$(date -u +%m%d_%H%MZ); mkdir -p "$O"; echo "$O" > $P/demo_runs/serve_spec_${W}_b$SB.last
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$O/queue.out"; }
for w in "$@"; do while kill -0 "$w" 2>/dev/null; do sleep 15; done; done
say "serve_spec b$SB $W: waited pids '$*' gone"; t0=$(date +%s)
while :; do
  say "serve_spec b$SB $W: start ($($P/bin/watch_local.sh 2>&1 | tail -n1 | cut -c1-140))"
  bash $HERE/serve_spec_${W}_window_v${WV:-22}.sh >> "$O/window.log" 2>&1; rc=$?; say "serve_spec b$SB $W: rc=$rc"
  [ $rc = 3 ] || break
  [ $(( $(date +%s) - t0 )) -gt ${MAXWAIT:-2400} ] && { say "serve_spec b$SB $W: giving up"; exit 3; }
  sleep 60
done
grep -E "^[0-9:]+Z (window |run.py rc|BOOT FAILED|STOP|WARN|WINDOW)|^(GATE|FACTS|INFO|AGENTX|FIRST BOOT|SERVE SPEC EVAL|COMPARE)" "$O/window.log" | cut -c1-330 | tee -a "$O/queue.out"; exit $rc
