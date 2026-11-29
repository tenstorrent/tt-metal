#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
for t in parts compact; do
  KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 r2_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -k "replay" -v --tb=short
  echo "$t: $(grep -c '^PASSED tests' $S/r2_$t.log) passed, $(grep -c '^FAILED tests' $S/r2_$t.log) failed"
  grep "^FAILED tests" $S/r2_$t.log | cut -c1-220
done
KVD_DESIGN=3 KVD_TOPK_DIR=$S/topk_mix KVD3=K=2 $S/kvd_run_mesh.sh 8x4 r2_bench.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_zz_push_vs_dispatch_real_scratch -s --tb=short
grep -o "PVD |.*" $S/r2_bench.log | sed 's/distinct\/chip mean *[0-9]* max *[0-9]* | //'
grep -m3 "TT_FATAL\|TT_THROW\|Error" $S/r2_bench.log | cut -c1-250
