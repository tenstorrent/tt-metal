#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
W=/home/pjosipovic/tt-metal-worktrees/kvd-pr
cd $W && env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR taskset -c 0,3-32,35-63 ./build_metal.sh --release > /tmp/ppc_build.log 2>&1 || { echo BUILD_FAIL; tail -30 /tmp/ppc_build.log | grep -i error; exit 1; }
echo BUILD_OK
T=tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py
M=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py
P=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
run() {  # mesh log [pytest args]
  local mesh=$1 log=$2; shift 2
  env W=$W LOGURU_LEVEL=WARNING ${KVD_ENV:-} timeout 5400 $S/kvd_run_mesh.sh $mesh $log "$@" --tb=short > /dev/null 2>&1
  echo "== $log: $(grep -c '^PASSED' $S/$log) passed, $(grep -c '^FAILED' $S/$log) failed, $(grep -c '^SKIPPED' $S/$log) skipped; $(grep SAFE_PYTEST_RESULT $S/$log)"
  grep "^FAILED" $S/$log | cut -c1-220 | head -5
}
run 8x4 f_op8.log $T -k "torus_xy and replay and not no_replay"
run 8x4 f_model.log "$M::test_sparse_mla_push_layers_chunked" "$M::test_sparse_mla_indexer_reuse_chunked"
KVD_ENV=KVD_MESH=4,4 run stage f_stage.log $T -k "torus_x and not torus_xy and ((parts and slabs8) or compact)"
echo FOLD_DONE
