#!/bin/bash
# usage: replay_ab.sh <mesh> <tag> <pairs> <pytest args...>: both arms the dispatch; A replay off, B replay on
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
mesh=$1; tag=$2; pairs=$3; shift 3
for i in $(seq 1 $pairs); do
  for arm in A B; do
    if [[ $arm == B ]]; then rp=1; else rp=0; fi
    env SPARSE_MLA_KVD_SPIKE=1 SPARSE_MLA_KVD_REPLAY=$rp KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
      SCRATCH_DUMP_OUT=$S/spike_out/$tag/$arm \
      $S/kvd_run_mesh.sh $mesh spike_${tag}_${arm}${i}.log "$@"
    echo "$tag $arm$i: $(grep -h ' untraced: \| traced: ' $S/spike_${tag}_${arm}${i}.log | sed 's/ (max.*//; s/glm_5_3-no_indexer sparse MLA //' | tr '\n' ' ')" >> $S/spike_${tag}_summary.log
  done
done
echo DONE >> $S/spike_${tag}_summary.log
