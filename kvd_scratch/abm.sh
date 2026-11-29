#!/bin/bash
# usage: abm.sh <mesh> <tag> <pairs> <pytest args...>: interleaved M (push, clean origin/main build in main-base) and
# C (sparse_kv_dispatch + replay, rebased branch). ARMS overrides (P: the branch's push, dumps for exactness).
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
mesh=$1; tag=$2; pairs=$3; shift 3
for i in $(seq 1 $pairs); do
  for arm in ${ARMS:-M C}; do
    case $arm in
      M) w=/home/pjosipovic/tt-metal-worktrees/main-base; sp=0; rp=0;;
      P) w=/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm; sp=0; rp=0;;
      C) w=/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm; sp=1; rp=1;;
    esac
    env SPARSE_MLA_REAL_DATA_4X4=1 W=$w SPARSE_MLA_KVD_SPIKE=$sp SPARSE_MLA_KVD_REPLAY=$rp KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
      SCRATCH_DUMP_OUT=$S/abm_out/$tag/$arm \
      $S/kvd_run_mesh.sh $mesh abm_${tag}_${arm}${i}.log "$@"
    echo "$tag $arm$i: $(grep -c ' traced: ' $S/abm_${tag}_${arm}${i}.log) traced, $(grep -m1 'EXIT=' $S/abm_${tag}_${arm}${i}.log) $(date -u +%H:%M)" >> $S/abm_${tag}_summary.log
  done
done
echo DONE >> $S/abm_${tag}_summary.log
