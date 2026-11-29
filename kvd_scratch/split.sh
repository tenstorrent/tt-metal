#!/bin/bash
# SDPA vs dispatch core split during SDPA || pre-send: dispatch columns / rows / planners; L42 256K+512K, full + shared.
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf
until grep -q DIAG2_DONE $S/diag2.out; do sleep 20; done
for mesh in carve 8x4; do
  for arm in c4r8p4 c4r10p16 c6r10p36 c8r10p48; do
    c=${arm#c}; c=${c%%r*}; r=${arm#*r}; r=${r%%p*}; p=${arm#*p}
    env W=/home/pjosipovic/tt-metal-worktrees/kvd-strip SPARSE_MLA_KVD_SPIKE=1 SPARSE_MLA_KVD_REPLAY=1 SPARSE_MLA_KVD_SPIKE_COLS=$c \
      SPARSE_MLA_KVD_SPIKE_ROWS=$r SPARSE_MLA_KVD_SPIKE_PRESEND_PLANNERS=$p SPARSE_MLA_REAL_DATA_4X4=1 KVD_DESIGN=3 KVD3=K=2 \
      TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
      $S/kvd_run_mesh.sh $mesh sp_${mesh}_$arm.log $T -k "L42 and (256k or 512k)" -s --tb=line
    echo "== split $mesh $arm: $(grep -hE '^glm_5_3\S* sparse MLA .* traced: ' $S/sp_${mesh}_$arm.log | sed -E 's/.*(glm_5_3\S*) sparse MLA .* (L42-max [0-9]+k) traced: ([0-9.]+) ms.*/\1 \2 \3;/' | sed 's/glm_5_3-no_indexer/shared/; s/glm_5_3 /full /' | tr '\n' ' ') $(grep -m1 EXIT= $S/sp_${mesh}_$arm.log) $(grep -m1 -oE 'TT_FATAL[^\\]{0,120}' $S/sp_${mesh}_$arm.log)"
  done
done
echo SPLIT_DONE
