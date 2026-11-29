#!/bin/bash
# Op graphs on the current code: now = PR defaults, now_wt = + worker TRISC offload. "before" (main) JSONs are kept.
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
G=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_zz_glm_op_graph_scratch.py
until grep -q WT1_DONE $S/wt1.out 2>/dev/null; do sleep 15; done
for mesh in 8x4 carve; do
  k="glm_5_3 and L42-max-512k"; [[ $mesh == carve ]] && k="glm_5_3 and (L42-max-512k or (no_indexer and L42-max-256k))"
  for arm in now now_wt; do
    e="KVD3=K=2"; [[ $arm == now_wt ]] && e="KVD3=K=2,WTRISC=1"
    rm -rf $S/opgraph/$mesh/$arm
    env W=/home/pjosipovic/tt-metal-worktrees/kvd-strip SPARSE_MLA_REAL_DATA_4X4=1 SPARSE_MLA_KVD_SPIKE=1 SPARSE_MLA_KVD_REPLAY=1 KVD_DESIGN=3 $e \
      TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR OPGRAPH_OUT=$S/opgraph/$mesh/$arm \
      $S/kvd_run_mesh.sh $mesh og2_${mesh}_$arm.log $G -k "$k" -s --tb=short
    echo "== opgraph $mesh $arm $(tail -1 $S/og2_${mesh}_$arm.log) $(ls $S/opgraph/$mesh/$arm 2>/dev/null | wc -l) json"
  done
done
echo OG2_DONE
