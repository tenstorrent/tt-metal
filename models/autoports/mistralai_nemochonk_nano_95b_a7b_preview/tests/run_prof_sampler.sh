#!/bin/bash
# Sampler profile job: segment timings, then the device profiler over the full traced step, then the sampler test.
cd ${SNAP:-/home/ttuser/bringup-nemochonk-claude/tt-metal}
T=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests
P=${SAMPLER_PROF_DIR:-/tmp/claude-1000/s/694443556565/scratchpad/sampler_prof}
rc=0
timeout 600 python -m $T.prof_sampler || rc=1
rm -rf $P; mkdir -p $P
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$P timeout 600 python -m $T.prof_sampler --profile $P || rc=1
timeout 600 python -m $T.test_sampler_card | grep -E "^(FAIL|RESULT)" || rc=1
exit $rc
