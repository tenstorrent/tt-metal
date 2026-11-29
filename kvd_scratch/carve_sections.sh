#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
for arm in A C; do
  case $arm in A) sp=0;; C) sp=1;; esac
  env SPARSE_MLA_KVD_SPIKE=$sp SPARSE_MLA_KVD_REPLAY=1 KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_TIME_SECTIONS=1     $S/kvd_run_mesh.sh carve sect_$arm.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf -k no_indexer -s --tb=line
  echo "== $arm $(tail -1 $S/sect_$arm.log)"; grep "^SECTION" $S/sect_$arm.log
done
