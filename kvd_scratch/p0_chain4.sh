#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/p0_build4.log 2>&1 || { echo BUILD_FAIL; grep -m5 "error" $S/p0_build4.log; exit 1; }
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 p0_parts2.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_parts -v --tb=short
grep -c PASSED $S/p0_parts2.log; tail -1 $S/p0_parts2.log
# carve gate + 8x4 gate: dispatch only (B arm), then compare with the earlier push outputs
for pair in "c6x carve SCRATCH_SP_AXIS=0" "c1x 8x4 X=1"; do
  set -- $pair; tag=$1; mesh=$2; shift 2
  rm -rf $S/spike_out/$tag
  env "$@" SPARSE_MLA_KVD_SPIKE=1 KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_DUMP_OUT=$S/spike_out/$tag/B \
    $S/kvd_run_mesh.sh $mesh spike_${tag}.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k no_indexer -s --tb=line
  echo "== $tag"; grep -h " untraced: \| traced: " $S/spike_${tag}.log | sed 's/ (max.*//; s/glm_5_3-no_indexer sparse MLA //'
done
$PY $S/cmp_out.py $S/spike_out/c6gate/A $S/spike_out/c6x/B
$PY $S/cmp_out.py $S/spike_out/d1/A $S/spike_out/c1x/B
