#!/bin/bash
# usage: misc_board_submit.sh <out dir> [repeats] [timeout s]  -- waits until no SDPA board run is pending (board
#   priority), then runs misc_board_pass.sh inside `regen board run`, retrying while the lock is busy (rc 99).
out=$1; reps=${2:-5}; to=${3:-14400}
T=$(cd "$(dirname "$0")" && pwd)
REGEN=/localdev/pmilenkovic/llk2-model-regen/bin/regen
RUN=/localdev/pmilenkovic/llk2-model-regen/runs/wan22_t2v_qb2-20261211-2106
while true; do
  if ps -eo args | grep -v grep | grep -q "board run.*k:ring_joint_sdpa"; then sleep 60; continue; fi
  $REGEN board run --run $RUN --item k:layer_norm_layernorm_9ccc0c3e --timeout $to -- $T/misc_board_pass.sh "$out" $reps
  rc=$?
  echo "$(date) board run rc=$rc"
  [ $rc -eq 99 ] || exit $rc
  sleep 60
done
