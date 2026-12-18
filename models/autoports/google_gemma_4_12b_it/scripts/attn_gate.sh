#!/bin/bash
# Gate for any change to the attention stage or its defaults (run through scripts/devjob.sh, ~6 min):
#   attention invariance (default and ring-4 stress), the attention suite, the generator checks that cross
#   prefill/decode, the B=16 decode sweep at 4K and 32K, and batched decode rows bitwise equal to solo runs.
# A default changes only after this passes with it. Extra env (e.g. ATTN_DYN=1) is passed through.
set -o pipefail
M=models.autoports.google_gemma_4_12b_it.tests
export GEMMA4_KV_DTYPE=${GEMMA4_KV_DTYPE:-bf16}
step() { echo "=== gate: $1"; }
step "attention invariance"; python -m $M.test_attn_stage --cases invariance || exit 1
step "attention invariance, ring 4"; ATTN_RING=4 python -m $M.test_attn_stage --cases invariance || exit 1
step "attention suite"; python -m $M.test_attn_stage --cases all || exit 1
step "generator"; python -m $M.test_generator resume decode_vs_prefill serving_flow batched remap || exit 1
step "decode sweep"; python -m $M.test_decode_sweep --points 16:4096 16:32768 || exit 1
step "decode rows vs solo"; python -m $M.test_decode_rows --texts agentic code reasoning window1536 --steps 300 || exit 1
echo "=== gate: PASS"
