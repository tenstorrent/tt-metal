#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/p0_build1.log 2>&1 || { echo BUILD_FAIL > $S/p0_chain1.done; exit 1; }
$S/kvd_run.sh p0_exact2.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_exact -k "fp8 and lanes1" -v --tb=short
$S/kvd_run.sh p0_parts.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_parts -v --tb=short
echo DONE > $S/p0_chain1.done
