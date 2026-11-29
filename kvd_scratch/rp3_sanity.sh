#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/build_rp3.log 2>&1 || { echo BUILD_FAIL; grep -m10 "error" $S/build_rp2.log; exit 1; }
# sanity: replay exactness incl. the 4-block (unaligned before the fix) case
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 rp3_parts.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_parts -k "replay" -v --tb=short
echo "parts: $(grep -c '^PASSED tests' $S/rp3_parts.log) passed, $(grep -c '^FAILED tests' $S/rp3_parts.log) failed, $(grep -c '^SKIPPED' $S/rp3_parts.log) skipped"
grep "^FAILED tests" $S/rp3_parts.log | cut -c1-200
