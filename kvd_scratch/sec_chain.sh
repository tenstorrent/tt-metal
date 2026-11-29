#!/bin/bash
# Per-section (synced, untraced) costs, the branch's push (P) vs dispatch (C), after the narrow chain.
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
until grep -q CHAIN_DONE $S/nar_chain.out 2>/dev/null; do sleep 30; done
for mesh in 8x4 carve; do
  for arm in P C; do
    case $arm in P) sp=0;; C) sp=1;; esac
    env SPARSE_MLA_REAL_DATA_4X4=1 SPARSE_MLA_KVD_SPIKE=$sp SPARSE_MLA_KVD_REPLAY=1 KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_TIME_SECTIONS=1 \
      $S/kvd_run_mesh.sh $mesh sec_${mesh}_$arm.log $T::test_sparse_mla_real_data_perf $T::test_sparse_mla_perf \
      -k "glm_5_3 and (L42-max-512k or L42-max-256k or L58-median-64k or long or warm)" -s --tb=line
    echo "== sec $mesh $arm $(tail -1 $S/sec_${mesh}_$arm.log) $(grep -c '^SECTION' $S/sec_${mesh}_$arm.log) sections"
  done
done
echo SEC_DONE
