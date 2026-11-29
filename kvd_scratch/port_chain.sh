#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/port_build.log 2>&1 || { echo BUILD_FAIL; grep -m10 "error" $S/port_build.log; exit 1; }
for t in exact parts compact; do
  k=""; [[ $t == exact ]] && k="fp8 and lanes1"
  KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 p_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t ${k:+-k "$k"} -v --tb=short
  echo "$t: $(grep -c '^PASSED' $S/p_$t.log) passed, $(grep -c '^FAILED' $S/p_$t.log) failed"
  grep -m4 "read a wrong row\|rows wrong\|sent by mistake\|TT_FATAL\|TT_THROW\|error:\|Timeout\|hang" $S/p_$t.log | cut -c1-250
done
KVD_DESIGN=3 KVD_TOPK_DIR=$S/topk_mix KVD3=K=2 $S/kvd_run_mesh.sh 8x4 p_bench.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_zz_push_vs_dispatch_real_scratch -s --tb=short
grep "placement on" $S/p_bench.log | sed 's/.*Op | //; s/(sparse.*//' | sort | uniq -c
grep -o "PVD |.*" $S/p_bench.log | sed 's/distinct\/chip mean *[0-9]* max *[0-9]* | //'
grep -m3 "TT_FATAL\|TT_THROW" $S/p_bench.log | cut -c1-250
