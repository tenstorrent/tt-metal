#!/bin/bash
# Grammar fold job (NEMOCHONK_SAMPLER_GMASK=fold: the vLLM mask applied inside LocalTopK v3, no GrammarMask program):
# LocalTopK with the mask == torch.topk of the masked shards (5 masks) and the traced step vs GrammarMask, then
# test_sampler_card and test_draw with the fold, then a profile with it.
set -o pipefail
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
P=${SAMPLER_PROF_DIR:-/tmp/claude-1000/s/694443556565/scratchpad/sampler_prof6}
rc=0
echo "[fold] test_topk32 (fold cases + step timings)"
timeout 900 python -m $T.test_topk32 | grep -E "^(ok|FAIL|RESULT|TIME|   first)" || rc=1
echo "[fold] test_sampler_card GMASK=fold"
NEMOCHONK_SAMPLER_GMASK=fold timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
echo "[fold] test_draw GMASK=fold"
NEMOCHONK_SAMPLER_GMASK=fold timeout 900 python -m $T.test_draw | grep -E "^(ok|FAIL|RESULT|TIME)" || rc=1
rm -rf $P; mkdir -p $P
echo "[fold] profile GMASK=fold"
NEMOCHONK_SAMPLER_GMASK=fold TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$P \
  timeout 600 python -m $T.prof_sampler --profile $P | grep -E "^(PROFILE|PROG|ZONE)" || rc=1
echo "[fold] rc=$rc"
exit $rc
