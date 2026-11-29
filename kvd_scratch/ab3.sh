#!/bin/bash
# usage: ab3.sh <mesh> <tag> <pairs> <pytest args...>: interleaved A push, B dispatch (replay off), C dispatch (replay on)
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
mesh=$1; tag=$2; pairs=$3; shift 3
for i in $(seq 1 $pairs); do
  for arm in ${ARMS:-A B C}; do
    case $arm in A) sp=0; rp=0;; B) sp=1; rp=0;; C) sp=1; rp=1;; esac
    env SPARSE_MLA_KVD_SPIKE=$sp SPARSE_MLA_KVD_REPLAY=$rp KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
      SCRATCH_DUMP_OUT=$S/spike_out/$tag/$arm \
      $S/kvd_run_mesh.sh $mesh spike_${tag}_${arm}${i}.log "$@"
    n=$(grep -c ' traced: ' $S/spike_${tag}_${arm}${i}.log)
    echo "$tag $arm$i: $n traced results, $(grep -m1 'EXIT=' $S/spike_${tag}_${arm}${i}.log)" >> $S/spike_${tag}_summary.log
  done
done
echo DONE >> $S/spike_${tag}_summary.log
