#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
/home/pjosipovic/tt-metal/python_env/bin/python3 $S/plan_gen_kernel.py || exit 1
git apply $S/plan_gen_py.patch || { echo PY_PATCH_FAIL; exit 1; }
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/build_gen.log 2>&1 || { echo BUILD_FAIL; grep -m10 "error" $S/build_gen.log; exit 1; }
echo BUILD_OK
for t in parts compact; do
  KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 gen_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -v --tb=short
  echo "$t: $(grep -c '^PASSED tests' $S/gen_$t.log) passed, $(grep -c '^FAILED tests' $S/gen_$t.log) failed, $(grep -c '^SKIPPED' $S/gen_$t.log) skipped $(tail -1 $S/gen_$t.log)"
  grep "^FAILED tests" $S/gen_$t.log | cut -c1-220 | head -5; grep -m3 "Downgrading\|status {" $S/gen_$t.log | cut -c1-200
done
grep "^PASSED tests" $S/gen_parts.log | grep -c replay_stale
ARMS="A C" $S/ab3.sh carve gen_carve 1 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k glm -s --tb=line
/home/pjosipovic/tt-metal/python_env/bin/python3 $S/cmp_out.py $S/spike_out/gen_carve/A $S/spike_out/gen_carve/C
for a in A1 C1; do grep -E " (un)?traced: " $S/spike_gen_carve_$a.log | cut -c1-110; done
