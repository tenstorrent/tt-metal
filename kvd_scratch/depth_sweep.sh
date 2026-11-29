#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
for cfg in "K=2" "K=2,POOL=3" "K=2,POOL=2" "K=2,B=8" ; do
  k=${cfg%%,B=*}; b=""; [[ $cfg == *B=8 ]] && b=8
  KVD_B=$b KVD_DESIGN=3 KVD_TOPK_DIR=$S/topk_mix KVD3=$k $S/kvd_run_mesh.sh 8x4 depth_${cfg//[=,]/_}.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_zz_push_vs_dispatch_real_scratch -s --tb=short
  echo "== $cfg" >> $S/depth_sweep.txt
  grep "L1 fit" $S/depth_${cfg//[=,]/_}.log | sed 's/.*L1 fit/L1 fit/; s/(L1 base.*//' | sort | uniq -c >> $S/depth_sweep.txt
  grep -o "PVD |.*" $S/depth_${cfg//[=,]/_}.log >> $S/depth_sweep.txt
done
echo DONE >> $S/depth_sweep.txt
