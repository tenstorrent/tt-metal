#!/usr/bin/env bash
# start_daemon.sh <arm> [chips]: one chip_queue daemon per arm, its own queue root, TMPDIR and chips
# (default chips: CHIPS_TT for tt, CHIPS_HAL for hal).
set -euo pipefail
source "$(dirname "$0")/../env.sh"; need EXP
arm=$1; A=$EXP/$arm
if [[ $arm == tt ]]; then def=${CHIPS_TT:-}; else def=${CHIPS_HAL:-}; fi
chip=${2:-$def}; [[ -n $chip ]] || { echo "no chips for $arm: pass them or set CHIPS_TT/CHIPS_HAL in .env" >&2; exit 1; }
export CHIP_QUEUE_ROOT=$A/queue CHIP_QUEUE_MAIN=$A/repo/tt_metal/tt-llk TMPDIR=$A/tmp
cd $A
setsid nohup python3 $HALX_DIR/queue/chip_queue_daemon.py daemon --chips $chip --compile-slots 2 --jobs 4 \
  > $A/daemon.log 2>&1 < /dev/null &
echo "$arm daemon pid $! on chips $chip"
