#!/bin/bash
# Fused candidate stage job: test_cand (vs the ttnn ops, timings), then the sampler card test with the candidate stage,
# then with the candidate stage + the fused grammar mask.
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
rc=0
timeout 900 python -m $T.test_cand || rc=1
echo "[cand] test_sampler_card with NEMOCHONK_SAMPLER_CAND=fused"
NEMOCHONK_SAMPLER_CAND=fused timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
echo "[cand] test_sampler_card with NEMOCHONK_SAMPLER_CAND=fused NEMOCHONK_SAMPLER_GMASK=fused"
NEMOCHONK_SAMPLER_CAND=fused NEMOCHONK_SAMPLER_GMASK=fused timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
exit $rc
