#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
for t in parts compact; do
  KVD_MESH=4,4 KVD_DESIGN=3 $S/kvd_run_mesh.sh carve cst_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -k "torus_xy" -v --tb=short
  echo "$t: $(grep -c '^PASSED tests' $S/cst_$t.log) passed, $(grep -c '^FAILED tests' $S/cst_$t.log) failed, $(grep -c '^SKIPPED' $S/cst_$t.log) skipped $(tail -1 $S/cst_$t.log)"
  grep "^FAILED tests" $S/cst_$t.log | cut -c1-220 | head -5; grep -m3 "AssertionError\|replay status" $S/cst_$t.log | cut -c1-250
done
