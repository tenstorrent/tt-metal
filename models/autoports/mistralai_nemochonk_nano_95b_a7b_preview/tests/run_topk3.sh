#!/bin/bash
# LocalTopK merge v3 (NEMOCHONK_SAMPLER_TOPK_WRITER=3) job, plus test_sampler_card at the HEAD defaults (LocalTopK
# writer 2 + the fused draw together, not run as a pair before the RC flip).
set -o pipefail
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
P=${SAMPLER_PROF_DIR:-/tmp/claude-1000/s/694443556565/scratchpad/sampler_prof5}
rc=0
echo "[topk3] test_sampler_card HEAD defaults"
timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
echo "[topk3] test_topk32 writer 3"
NEMOCHONK_SAMPLER_TOPK_WRITER=3 timeout 900 python -m $T.test_topk32 | grep -E "^(ok|FAIL|RESULT|TIME)" || rc=1
echo "[topk3] test_sampler_card writer 3"
NEMOCHONK_SAMPLER_TOPK_WRITER=3 timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
echo "[topk3] test_draw writer 3"
NEMOCHONK_SAMPLER_TOPK_WRITER=3 timeout 900 python -m $T.test_draw | grep -E "^(ok|FAIL|RESULT|TIME)" || rc=1
rm -rf $P; mkdir -p $P
echo "[topk3] profile writer 3 (draw default)"
NEMOCHONK_SAMPLER_TOPK_WRITER=3 TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$P \
  timeout 600 python -m $T.prof_sampler --profile $P | grep -E "^(PROFILE|PROG|ZONE)" || rc=1
echo "[topk3] rc=$rc"
exit $rc
