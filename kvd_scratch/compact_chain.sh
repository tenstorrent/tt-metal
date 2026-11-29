#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/compact_build.log 2>&1 || { echo BUILD_FAIL; grep -m10 "error" $S/compact_build.log; exit 1; }
for t in compact parts; do
  KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 c_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -v --tb=short
  echo "$t: $(grep -c '^PASSED' $S/c_$t.log) passed, $(grep -c '^FAILED' $S/c_$t.log) failed"; grep -m4 "read a wrong row\|rows wrong\|TT_FATAL\|TT_THROW\|error:" $S/c_$t.log | cut -c1-250
done
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 c_exact.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_exact -k "fp8 and lanes1" -v --tb=short
echo "exact: $(grep -c '^PASSED' $S/c_exact.log) passed, $(grep -c '^FAILED' $S/c_exact.log) failed"
