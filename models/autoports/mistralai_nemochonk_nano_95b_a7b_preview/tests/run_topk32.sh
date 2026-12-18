#!/bin/bash
# Fused per-chip top-32 job: test_topk32 (vs torch, timings), then the sampler card test with it (with the default
# fused candidate stage, and with the ttnn candidate ops).
set -o pipefail
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
rc=0
timeout 900 python -m $T.test_topk32 || rc=1
echo "[topk32] test_sampler_card with NEMOCHONK_SAMPLER_TOPK=fused (CAND default fused)"
NEMOCHONK_SAMPLER_TOPK=fused timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT|ok)" || rc=1
echo "[topk32] test_sampler_card with NEMOCHONK_SAMPLER_TOPK=fused NEMOCHONK_SAMPLER_CAND=ttnn"
NEMOCHONK_SAMPLER_TOPK=fused NEMOCHONK_SAMPLER_CAND=ttnn timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT|ok)" || rc=1
echo "[topk32] rc=$rc"
exit $rc
