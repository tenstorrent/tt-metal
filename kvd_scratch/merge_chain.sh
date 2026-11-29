#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/merge_build.log 2>&1 || { echo BUILD_FAIL; grep -m8 "error" $S/merge_build.log; exit 1; }
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 merge_exact.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_exact -k "fp8 and lanes1" -v --tb=short
echo "exact: $(grep -c ' PASSED' $S/merge_exact.log) passed, $(grep -c ' FAILED' $S/merge_exact.log) failed"; grep -m3 "TT_FATAL\|TT_THROW" $S/merge_exact.log | cut -c1-250
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 merge_parts.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_parts -v --tb=short
echo "parts: $(grep -c ' PASSED' $S/merge_parts.log) passed, $(grep -c ' FAILED' $S/merge_parts.log) failed"; grep -m3 "TT_FATAL\|TT_THROW" $S/merge_parts.log | cut -c1-250
