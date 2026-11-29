#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/union_build.log 2>&1 || { echo BUILD_FAIL; grep -m8 "error" $S/union_build.log; exit 1; }
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 union_exact.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_exact -k "fp8 and lanes1" -v --tb=short
echo "exact: $(grep -c '^PASSED' $S/union_exact.log) passed, $(grep -c '^FAILED' $S/union_exact.log) failed"; grep -m3 "TT_FATAL\|TT_THROW\|rows wrong" $S/union_exact.log | cut -c1-250
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 union_parts.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_parts -v --tb=short
echo "parts: $(grep -c '^PASSED' $S/union_parts.log) passed, $(grep -c '^FAILED' $S/union_parts.log) failed"; grep -m3 "TT_FATAL\|TT_THROW" $S/union_parts.log | cut -c1-250
KVD_DESIGN=3 KVD_TOPK_DIR=$S/topk_mix KVD3=K=2 $S/kvd_run_mesh.sh 8x4 union_bench.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_zz_push_vs_dispatch_real_scratch -s --tb=short
grep -o "PVD |.*" $S/union_bench.log | sed 's/distinct\/chip mean *[0-9]* max *[0-9]* | //'
grep -m3 "TT_FATAL\|TT_THROW" $S/union_bench.log | cut -c1-250
