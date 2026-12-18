#!/bin/bash
# Fused draw job: test_draw (device token == host emulation, timings of every fast-piece combination), then the
# sampler card test with the draw, and with the draw + the fused per-chip top-32.
set -o pipefail
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
rc=0
timeout 900 python -m $T.test_draw || rc=1
echo "[draw] test_sampler_card with NEMOCHONK_SAMPLER_DRAW=fused"
NEMOCHONK_SAMPLER_DRAW=fused timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT|ok)" || rc=1
echo "[draw] test_sampler_card with NEMOCHONK_SAMPLER_DRAW=fused NEMOCHONK_SAMPLER_TOPK=fused"
NEMOCHONK_SAMPLER_DRAW=fused NEMOCHONK_SAMPLER_TOPK=fused timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT|ok)" || rc=1
echo "[draw] rc=$rc"
exit $rc
