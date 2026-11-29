#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf
for mesh in 8x4 carve; do
  for arm in beside alone; do
    e=""; [[ $arm == alone ]] && e="SCRATCH_NO_PRESEND=1"
    env W=/home/pjosipovic/tt-metal-worktrees/kvd-strip $e KVD_PLACEMENT_LOG=1 TT_LOGGER_LEVEL=Info SPARSE_MLA_KVD_SPIKE=1 SPARSE_MLA_KVD_REPLAY=1 \
      SPARSE_MLA_REAL_DATA_4X4=1 KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
      $S/kvd_run_mesh.sh $mesh map_${mesh}_$arm.log $T -k "no_indexer and L42-max-64k" -s --tb=line
    echo "== map $mesh $arm: $(grep -c KVDMAP $S/map_${mesh}_$arm.log) maps $(grep -m1 EXIT= $S/map_${mesh}_$arm.log)"
  done
done
echo MAP_DONE
