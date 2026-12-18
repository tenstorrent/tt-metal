#!/bin/bash
# Sampler job after the LocalTopK flip: LocalTopK alone (correctness + timing), the fused draw (test_draw with the
# fixed distribution check), then the device profiler over the traced step with LocalTopK + the draw (programs, gaps,
# LocalTopK zones).
set -o pipefail
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
P=${SAMPLER_PROF_DIR:-/tmp/claude-1000/s/694443556565/scratchpad/sampler_prof2}
rc=0
timeout 900 python -m $T.test_topk32 | grep -E "^(ok|FAIL|RESULT|TIME)" || rc=1
timeout 900 python -m $T.test_draw | grep -E "^(ok|FAIL|RESULT|TIME)" || rc=1
rm -rf $P; mkdir -p $P
NEMOCHONK_SAMPLER_DRAW=fused TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$P timeout 600 python -m $T.prof_sampler --profile $P \
  | grep -E "^(PROFILE|PROG|ZONE)" || rc=1
echo "[prof2] rc=$rc"
exit $rc
