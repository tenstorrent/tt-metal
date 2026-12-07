#!/bin/bash
# Short-prompt prefill stage split (offline, tests/test_prefill_speed.py --prof, served buckets, device PLE): 128 tokens
# (Sp 128) and 150 tokens (Sp 512). Under devjob from the repo root.
cd "$(dirname "$0")/../../../.." || exit 1
T=models.autoports.qwen_qwen4_35b_a3b.tests.test_prefill_speed
for n in 128 150; do
  echo "RUN len $n"
  python -m $T --len $n --chunk 8192 --buckets --ple dev --reps 3 --prof 2>&1 | grep -E "^rep|^len|profiled|Error|Traceback" | cut -c1-900
done
