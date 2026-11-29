#!/bin/bash
# per-section timing (untraced, synced): A push, A2 push no presend, C dispatch, C2 dispatch no presend, G push on the dispatch's 40-core grid
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
for arm in A A2 C C2 G; do
  sp=0; extra=""
  case $arm in C|C2) sp=1;; esac
  case $arm in A2|C2) extra="SCRATCH_NO_PRESEND=1";; G) extra="SCRATCH_SPIKE_GRID=1";; esac
  env $extra SPARSE_MLA_KVD_SPIKE=$sp SPARSE_MLA_KVD_REPLAY=1 KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_TIME_SECTIONS=1     $S/kvd_run_mesh.sh carve ovl_$arm.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf -k no_indexer -s --tb=line
done
/home/pjosipovic/tt-metal/python_env/bin/python3 $S/ovl_table.py
