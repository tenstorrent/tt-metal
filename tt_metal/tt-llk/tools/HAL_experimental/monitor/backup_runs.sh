#!/usr/bin/env bash
# Copies every perf run parquet of the live HAL arms out of their repos into $SWEEP_BACKUP every 5 minutes, so the
# framework's run-dir pruning cannot lose a sweep. Read-only on the arms.
source "$(dirname "$0")/../env.sh"; need SWEEP_BACKUP EXP EXP_OPUS_HAL
while true; do
  for pair in "fable_hal:$EXP/hal" "opus_hal:$EXP_OPUS_HAL/hal"; do
    n=${pair%%:*}; R=${pair#*:}/repo/tt_metal/tt-llk/perf_data/runs
    for d in "$R"/*/; do d=${d%/}; [[ -L $d ]] && continue
      for f in "$d"/*.parquet; do [[ -f $f ]] || continue; mkdir -p "$SWEEP_BACKUP/$n/${d##*/}"; cp -pu "$f" "$SWEEP_BACKUP/$n/${d##*/}/"; done
    done
  done
  sleep 300
done
