#!/bin/bash
# Fused grammar mask job: bit-exact check + timings (test_gmask), then the sampler card test with the fused mask on.
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
rc=0
timeout 900 python -m $T.test_gmask || rc=1
echo "[gmask] test_sampler_card with NEMOCHONK_SAMPLER_GMASK=fused"
NEMOCHONK_SAMPLER_GMASK=fused timeout 900 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
exit $rc
