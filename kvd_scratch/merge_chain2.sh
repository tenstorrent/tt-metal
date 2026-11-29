#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 merge_exact_y.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_exact -k "fp8 and lanes1 and torus_y" -v --tb=short
echo "torus_y rerun: $(grep -c '^PASSED' $S/merge_exact_y.log) passed, $(grep -c '^FAILED' $S/merge_exact_y.log) failed"
grep "needed rows wrong" $S/merge_exact_y.log | cut -c1-200
rm -rf $S/spike_out/m1; rm -f $S/spike_m1_summary.log
$S/spike_ab.sh 8x4 m1 1 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k no_indexer -s --tb=line > /dev/null 2>&1
cut -c1-170 $S/spike_m1_summary.log
$PY $S/cmp_out.py $S/spike_out/m1/A $S/spike_out/m1/B
