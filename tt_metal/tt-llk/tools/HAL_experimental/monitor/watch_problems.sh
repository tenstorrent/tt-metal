#!/usr/bin/env bash
# Exits with a message on the first problem: test/infra files changed or an arm's queue daemon is down; also exits when
# an arm writes final.json status=done. ARMS picks the arms; CHIPS overrides CHIPS_TT/CHIPS_HAL for the daemon check.
source "$(dirname "$0")/../env.sh"; need EXP
while true; do
  for arm in ${ARMS:-tt hal}; do
    L=$EXP/$arm/repo/tt_metal/tt-llk
    root=$(git -C $L rev-list --max-parents=0 HEAD)
    ch=$( { git -C $L status --porcelain -- tests tools/tests .claude; git -C $L diff --name-only $root HEAD -- tests tools/tests .claude; } | grep -v "perf_data\|__pycache__\|\.pytest_cache" | head -5)
    [[ -n "$ch" ]] && { echo "PROBLEM $arm: test/infra files changed: $ch"; exit 1; }
    if [[ $arm == tt ]]; then def=${CHIPS_TT:-}; else def=${CHIPS_HAL:-}; fi
    pgrep -f "chip_queue_daemon.py daemon --chips ${CHIPS:-$def}" >/dev/null || { echo "PROBLEM $arm: queue daemon is down"; exit 1; }
    python3 -c "import json,sys;sys.exit(0 if json.load(open('$EXP/$arm/final.json')).get('status')=='done' else 1)" 2>/dev/null && [[ ! -e $EXP/$arm/.done_seen ]] && { touch $EXP/$arm/.done_seen; echo "DONE $arm: final.json status=done"; exit 0; }
  done
  sleep 20
done
