#!/bin/bash
# Reordered: (1) L42 shared layer M/C/P both meshes, (2) section costs P vs C, (3) every case M vs C, 2 pairs.
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
run() {  # run <mesh> <tag> <pairs> <arms> <-k expr> [tests...]
  local mesh=$1 tag=$2 pairs=$3 arms=$4 k=$5; shift 5
  rm -rf $S/abm_out/$tag; rm -f $S/abm_${tag}_*
  ARMS="$arms" $S/abm.sh $mesh $tag $pairs "$@" -k "$k" -s --tb=line
  if [[ $arms == *P* ]]; then echo "== $tag exactness P vs C:"; $PY $S/cmp_out.py $S/abm_out/$tag/P $S/abm_out/$tag/C; fi
  echo "== $tag table (variant|case|mode|main push|dispatch|ratio|n):"; $PY $S/abm_ratio.py $tag $pairs
}
for mesh in 8x4 carve; do run $mesh n1_$mesh 1 "M C P" "no_indexer and L42 and (256k or 512k)" $T::test_sparse_mla_real_data_perf; done
echo STAGE1_DONE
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
for mesh in 8x4 carve; do run $mesh n2_$mesh 2 "M C" "glm_5_3" $T::test_sparse_mla_real_data_perf $T::test_sparse_mla_perf; done
echo CHAIN_DONE
