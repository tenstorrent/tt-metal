#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/build_crta.log 2>&1 || { echo BUILD_FAIL; grep -m10 "error" $S/build_crta.log; exit 1; }
for t in parts compact; do
  KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 crta_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -v --tb=short
  echo "$t: $(grep -c '^PASSED tests' $S/crta_$t.log) passed, $(grep -c '^FAILED tests' $S/crta_$t.log) failed, $(grep -c '^SKIPPED' $S/crta_$t.log) skipped $(tail -1 $S/crta_$t.log)"
  grep "^FAILED tests" $S/crta_$t.log | cut -c1-200 | head -5
  grep -q "^FAILED tests" $S/crta_$t.log && exit 1
done
cp $S/carve_bench.log $S/carve_bench_before.log
bash $S/carve_bench.sh
