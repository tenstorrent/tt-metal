#!/bin/bash
# Interleaved pairs: main (M) vs dispatch on the top rows (T4: 4 rows / 24 planners, T3: 3 rows / 12 planners).
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf
for mesh in 8x4 carve; do
  k="L42-max-512k"; [[ $mesh == carve ]] && k="L42 and (512k or (no_indexer and 256k))"
  for i in 1 2; do
    for arm in M T4 T3; do
      w=/home/pjosipovic/tt-metal-worktrees/kvd-strip; e="SPARSE_MLA_KVD_SPIKE=1 SPARSE_MLA_KVD_REPLAY=1"
      case $arm in
        M) w=/home/pjosipovic/tt-metal-worktrees/main-base; e="SPARSE_MLA_KVD_SPIKE=0";;
        T4) e="$e SPARSE_MLA_KVD_SPIKE_TOP=4 SPARSE_MLA_KVD_SPIKE_PRESEND_PLANNERS=24";;
        T3) e="$e SPARSE_MLA_KVD_SPIKE_TOP=3 SPARSE_MLA_KVD_SPIKE_PRESEND_PLANNERS=12";;
      esac
      env W=$w $e SPARSE_MLA_REAL_DATA_4X4=1 KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
        $S/kvd_run_mesh.sh $mesh cf_${mesh}_${arm}$i.log $T -k "$k" -s --tb=line
      echo "== cf $mesh $arm$i: $(grep -hE '^glm_5_3\S* sparse MLA .* traced: ' $S/cf_${mesh}_${arm}$i.log | sed -E 's/.*(glm_5_3\S*) sparse MLA .* (L42-max [0-9]+k) traced: ([0-9.]+) ms.*/\1 \2 \3;/' | sed 's/glm_5_3-no_indexer/shared/; s/glm_5_3 /full /' | tr '\n' ' ') $(grep -m1 -oE 'TT_FATAL[^\\]{0,160}' $S/cf_${mesh}_${arm}$i.log)"
    done
  done
  echo "MESH_DONE $mesh"
done
echo CONF_DONE
