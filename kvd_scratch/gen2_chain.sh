#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/build_gen2.log 2>&1 || { echo BUILD_FAIL; exit 1; }
echo BUILD_OK
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 gen2_parts.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_parts -k "replay_stale or (replay and torus_xy)" -v --tb=short
echo "parts: $(grep -c '^PASSED tests' $S/gen2_parts.log) passed, $(grep -c '^FAILED tests' $S/gen2_parts.log) failed, $(grep -c '^SKIPPED' $S/gen2_parts.log) skipped $(tail -1 $S/gen2_parts.log)"
grep "^FAILED tests" $S/gen2_parts.log | cut -c1-200; grep -m3 "status {" $S/gen2_parts.log | cut -c1-200
