#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/build_sp.log 2>&1 || { echo BUILD_FAIL; grep -m5 error $S/build_sp.log; exit 1; }
echo BUILD_OK
for t in parts compact; do
  KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 sp_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -k "torus_xy" -v --tb=short
  echo "$t: $(grep -c '^PASSED tests' $S/sp_$t.log) passed, $(grep -c '^FAILED tests' $S/sp_$t.log) failed $(tail -1 $S/sp_$t.log)"
done
# CI-style A/B on both meshes (real data + gate), 3 pairs
for m in 8x4 carve; do
  tag=sp_$m; rm -rf $S/spike_out/$tag $S/spike_out/${tag}_gate; rm -f $S/spike_${tag}_summary.log $S/spike_${tag}_gate_summary.log
  ARMS="A C" $S/ab3.sh $m $tag 3 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf -k no_indexer -s --tb=line
  ARMS="A C" $S/ab3.sh $m ${tag}_gate 3 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k glm -s --tb=line
  echo "== $m real"; $PY $S/ratio3.py $tag 3 | awk '{print $1,$2,$3,$4,$5,$6,$7,$NF-0}' | cut -c1-200
  echo "== $m exactness"; $PY $S/cmp_out.py $S/spike_out/$tag/A $S/spike_out/$tag/C | grep -vc "bit-exact"; $PY $S/cmp_out.py $S/spike_out/${tag}_gate/A $S/spike_out/${tag}_gate/C | grep -vc "bit-exact"
done
echo CHAIN_DONE
