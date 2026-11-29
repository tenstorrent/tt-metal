#!/bin/bash
# Carve then 8x4, full layer L42 512K real data: where does the dispatch full layer lose time?
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf
while kill -0 1493707 2>/dev/null; do sleep 5; done
for mesh in carve 8x4; do
  for arm in main d0 nopre norep; do
    w=/home/pjosipovic/tt-metal-worktrees/kvd-strip; e="SPARSE_MLA_KVD_SPIKE=1 SPARSE_MLA_KVD_REPLAY=1"
    case $arm in
      main) w=/home/pjosipovic/tt-metal-worktrees/main-base; e="SPARSE_MLA_KVD_SPIKE=0";;
      nopre) e="$e SCRATCH_NO_PRESEND=1";;
      norep) e="SPARSE_MLA_KVD_SPIKE=1 SPARSE_MLA_KVD_REPLAY=0";;
    esac
    env W=$w $e SPARSE_MLA_REAL_DATA_4X4=1 KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
      $S/kvd_run_mesh.sh $mesh df_${mesh}_$arm.log $T -k "L42-max-512k and not no_indexer" -s --tb=line
    echo "== diag $mesh $arm: $(grep -hoE '(un)?traced: [0-9.]+ ms' $S/df_${mesh}_$arm.log | tr '\n' ' ') $(grep -m1 EXIT= $S/df_${mesh}_$arm.log)"
  done
done
echo DIAG_DONE
