#!/bin/bash
# Is the short prefill host-bound? test_prefill_speed --cprofile at 150 tokens (Sp 512, served buckets, device PLE):
# host time per function, time blocked on the device. Under devjob from the repo root.
cd "$(dirname "$0")/../../../.." || exit 1
T=models.autoports.qwen_qwen4_35b_a3b.tests.test_prefill_speed
for n in ${PF_LENS:-150}; do
  echo "RUN len $n"
  python -m $T --len $n --chunk 8192 --buckets --ple dev --reps 3 --cprofile ${PF_OPCOUNT:+--opcount} 2>&1 | grep -vE "warning|DEBUG|^ *$" | cut -c1-220
done
