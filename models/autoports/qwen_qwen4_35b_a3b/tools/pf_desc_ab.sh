#!/bin/bash
# QWEN4_PF_DESC_CACHE A/B (offline, served buckets, device PLE): plain time with the cache off then on (same process
# order per leg), and the bitwise last-token logits check against the flipped setting. Under devjob from the repo root.
cd "$(dirname "$0")/../../../.." || exit 1
T=models.autoports.qwen_qwen4_35b_a3b.tests.test_prefill_speed
for n in ${PF_LENS:-150 128 699}; do
  for c in 0 1; do
    echo "RUN len $n cache $c"
    QWEN4_PF_DESC_CACHE=$c python -m $T --len $n --chunk 8192 --buckets --ple dev --reps 5 --cmp-desc 2>&1 \
      | grep -E "^rep|^len|pf_desc|cmp-desc|^PASS|^FAIL|Error|Traceback" | cut -c1-400
  done
done
