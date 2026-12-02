#!/usr/bin/env bash
# run_opus.sh: rebuild both arms for an Opus 5.5 xhigh rerun in $EXP_OPUS (fresh arms, same baselines, same chips).
# Call only after both Fable arms (in $EXP) have stopped. Then: EXP=$EXP_OPUS MODEL=opus EFFORT=xhigh run/launch.sh <arm>
set -euo pipefail
source "$(dirname "$0")/../env.sh"; need EXP EXP_OPUS
pgrep -f "$EXP/(tt|hal)/config" >/dev/null && { echo "a Fable agent is still running"; exit 1; } || true
for p in $(pgrep -f "chip_queue_daemon.py daemon"); do kill $p; done; sleep 2
export EXP=$EXP_OPUS
bash $HALX_DIR/setup/setup.sh; bash $HALX_DIR/setup/make_tools.sh
bash $HALX_DIR/setup/start_daemon.sh tt; bash $HALX_DIR/setup/start_daemon.sh hal
echo ready
