#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/rest_build.log 2>&1 || { echo BUILD_FAIL; exit 1; }
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 rest_parts.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_parts -v --tb=short
echo "parts: $(grep -c '^PASSED' $S/rest_parts.log) passed, $(grep -c '^FAILED' $S/rest_parts.log) failed"; grep -m3 "rows wrong\|sent by mistake\|TT_FATAL" $S/rest_parts.log | cut -c1-200
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 rest_exact.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_exact -k "fp8 and lanes1" -v --tb=short
echo "exact: $(grep -c '^PASSED' $S/rest_exact.log) passed, $(grep -c '^FAILED' $S/rest_exact.log) failed"
for pair in "c6r carve SCRATCH_SP_AXIS=0" "c1r 8x4 X=1"; do
  set -- $pair; tag=$1; mesh=$2; shift 2
  rm -rf $S/spike_out/$tag; rm -f $S/spike_${tag}_summary.log
  env "$@" $S/spike_ab.sh $mesh $tag 1 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k no_indexer -s --tb=line > /dev/null 2>&1
  cut -c1-170 $S/spike_${tag}_summary.log; $PY $S/cmp_out.py $S/spike_out/$tag/A $S/spike_out/$tag/B
done
rm -rf $S/spike_out/c1rr; rm -f $S/spike_c1rr_summary.log
$S/spike_ab.sh 8x4 c1rr 1 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf -k "no_indexer and (64k or 128k)" -s --tb=line > /dev/null 2>&1
for a in A B; do echo "-- $a"; grep -h " traced: " $S/spike_c1rr_${a}1.log | sed 's/ (max.*//; s/glm_5_3-no_indexer sparse MLA Galaxy real //'; done
$PY $S/cmp_out.py $S/spike_out/c1rr/A $S/spike_out/c1rr/B
