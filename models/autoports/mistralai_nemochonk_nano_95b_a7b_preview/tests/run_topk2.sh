#!/bin/bash
# LocalTopK merge v2 (NEMOCHONK_SAMPLER_TOPK_WRITER=2) job: test_topk32 (exact vs torch.topk + timing), test_sampler_card,
# test_draw with it and with the default writer (TTSampling-level reference now from the sampler's own top-k), then the
# device profiler over the traced step with writer 2 + the draw.
set -o pipefail
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
P=${SAMPLER_PROF_DIR:-/tmp/claude-1000/s/694443556565/scratchpad/sampler_prof4}
rc=0
echo "[topk2] test_topk32 writer 2"
NEMOCHONK_SAMPLER_TOPK_WRITER=2 timeout 900 python -m $T.test_topk32 | grep -E "^(ok|FAIL|RESULT|TIME)" || rc=1
echo "[topk2] test_sampler_card writer 2"
NEMOCHONK_SAMPLER_TOPK_WRITER=2 timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
echo "[topk2] test_draw writer 2"
NEMOCHONK_SAMPLER_TOPK_WRITER=2 timeout 900 python -m $T.test_draw | grep -E "^(ok|FAIL|RESULT|TIME)" || rc=1
echo "[topk2] test_draw default writer"
timeout 900 python -m $T.test_draw | grep -E "^(ok|FAIL|RESULT|TIME)" || rc=1
rm -rf $P; mkdir -p $P
echo "[topk2] profile writer 2 + draw"
NEMOCHONK_SAMPLER_TOPK_WRITER=2 NEMOCHONK_SAMPLER_DRAW=fused TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$P \
  timeout 600 python -m $T.prof_sampler --profile $P | grep -E "^(PROFILE|PROG|ZONE)" || rc=1
echo "[topk2] rc=$rc"
exit $rc
