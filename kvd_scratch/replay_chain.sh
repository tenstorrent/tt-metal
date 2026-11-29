#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
for t in parts compact; do
  KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 r_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -k "torus_xy and replay" -v --tb=short
  echo "$t: $(grep -c 'PASSED' $S/r_$t.log) passed, $(grep -c 'FAILED' $S/r_$t.log) failed"
  grep -m4 "rows wrong\|sent by mistake\|TT_FATAL\|TT_THROW\|error:\|Timeout\|hang\|assert" $S/r_$t.log | cut -c1-250
done
