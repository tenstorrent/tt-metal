#!/bin/bash
# One all-gather job (NEMOCHONK_SAMPLER_AG=one: LocalTopK v3 writes values + index bits in one bf16 [32, 64], gathered
# once, read by the candidate stage with CAND_PACKED): test_topk32 (packed output bit-exact, same tokens as two
# gathers, step times; also the fold cases), test_sampler_card and test_draw with AG=one, test_sampler_card with
# AG=one + GMASK=fold, a profile with AG=one.
set -o pipefail
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
P=${SAMPLER_PROF_DIR:-/tmp/claude-1000/s/694443556565/scratchpad/sampler_prof7}
rc=0
echo "[ag1] test_topk32"
timeout 900 python -m $T.test_topk32 | grep -E "^(ok|FAIL|RESULT|TIME|   first)" || rc=1
echo "[ag1] test_sampler_card AG=one"
NEMOCHONK_SAMPLER_AG=one timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
echo "[ag1] test_draw AG=one"
NEMOCHONK_SAMPLER_AG=one timeout 900 python -m $T.test_draw | grep -E "^(ok|FAIL|RESULT|TIME)" || rc=1
echo "[ag1] test_sampler_card AG=one GMASK=fold"
NEMOCHONK_SAMPLER_AG=one NEMOCHONK_SAMPLER_GMASK=fold timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
rm -rf $P; mkdir -p $P
echo "[ag1] profile AG=one GMASK=fold"
NEMOCHONK_SAMPLER_AG=one NEMOCHONK_SAMPLER_GMASK=fold TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$P \
  timeout 600 python -m $T.prof_sampler --profile $P | grep -E "^(PROFILE|PROG|ZONE)" || rc=1
echo "[ag1] rc=$rc"
exit $rc
