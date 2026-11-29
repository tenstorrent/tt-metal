#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/kvd-pr
cd $W && env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR taskset -c 0,3-32,35-63 ./build_metal.sh --release > /tmp/ppc_build.log 2>&1 || { echo BUILD_FAIL; grep -m5 "error" /tmp/ppc_build.log; exit 1; }
echo BUILD_OK
T=tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py
M=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py
PP=models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_sparse_push_plan.py
U=tests/ttnn/unit_tests/operations/experimental/test_sparse_kv_push.py
run() {
  local mesh=$1 log=$2; shift 2
  env W=$W LOGURU_LEVEL=WARNING ${KVD_ENV:-} timeout 5400 $S/kvd_run_mesh.sh $mesh $log "$@" --tb=short > /dev/null 2>&1
  echo "== $log: $(grep -c '^PASSED' $S/$log) passed, $(grep -c '^FAILED' $S/$log) failed, $(grep -c '^SKIPPED' $S/$log) skipped; $(grep SAFE_PYTEST_RESULT $S/$log)"
  grep "^FAILED" $S/$log | cut -c1-220 | head -5
}
run 8x4 s3_plan.log $PP "$U::test_sparse_kv_push_determinism" "$U::test_sparse_kv_push_traced"
run 8x4 s3_op8.log $T -k "torus_xy and replay and not no_replay"
run 8x4 s3_model.log "$M::test_sparse_mla_push_layers_chunked" "$M::test_sparse_mla_indexer_reuse_chunked"
KVD_ENV=KVD_MESH=4,4 run stage s3_stage.log $T -k "torus_x and not torus_xy and ((parts and slabs8) or compact)"
for m in 8x4 carve stage; do NEW_W=$W RAW=ab_s3_raw.csv OUT=ab_s3.csv $S/ab2.sh $m s3_$m all; done
echo S3_DONE
