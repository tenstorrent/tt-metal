#!/bin/bash
# submit832.sh <tag>...: submits t832's exabox runs through tt-project/exabox/submit.sh, one after the other (the
# wrapper takes the exabox lock per call), and records "<tag> <run>" lines in $S. Run it detached:
#   ttp detach sub832 --idle-ok "waits on the exabox wrapper" -- tt-project/t832/submit832.sh eros243
# A tag already in $S is not submitted again. Each call's output: $D/sub-<tag>.log.
# The worktree's folder name is the exabox tree: t789b = task #789's code head d2306e205dc8, built there, with the
# 243-frame Sol kernels of #789's run in its kernel cache.
cd /home/smarton/fasth3/tt-metal || exit 2
X=tt-project/exabox/submit.sh; T=tt-project/t832; D=/home/smarton/fasth3/data/t832; S=$D/exa.runs
WT=$D/wt/t789b
mkdir -p $D; touch $S
sub() {  # <tag> <node> <minutes> <repeat> <purpose> <K=V>...
  local tag=$1 node=$2 min=$3 rep=$4 purpose=$5 envs=() e run rc; shift 5
  if grep -q "^$tag " $S; then echo "[t832] $tag already submitted: $(grep "^$tag " $S)"; return 0; fi
  for e in "$@"; do envs+=(--env "$e"); done
  $X $WT $T/h3-832.sh --with $T/test_t832_drive.py "${envs[@]}" --node $node --time $min --repeat $rep --wait-node 60 \
    --name t832-$tag --purpose "$purpose" 2>&1 | tee $D/sub-$tag.log; rc=${PIPESTATUS[0]}
  run=$(sed -n 's/^run=//p' $D/sub-$tag.log | tail -1)
  [ -n "$run" ] || { echo "[t832] $tag: no run name (submit rc $rc)"; return 1; }
  echo "$tag $run" >> $S
}
rc=0
for tag in "$@"; do
  case $tag in
    # step 1, the stop condition: 10Eros-Max, 10 s, Sol, seed 0: 3 default gens then 3 gens of k=2 at 896x512,
    # 4 forwards; then the same at 8 forwards (k=2 and k=4) if the job has time left
    eros243) sub $tag auto 25 2 "t832 low-res first steps, 10Eros-Max 10 s Sol: default against k=2 at 896x512 in repeated blocks, 4 then 8 forwards" \
      T832_MODEL=eros T832_FRAMES=243 T832_ARM=sol "T832_BLOCKS=4:0,4:2@2/3+8:0,8:2@2/3,8:4@2/3" T832_REPS=3 T832_SEEDS=0 || rc=1;;
    *) echo "[t832] unknown tag $tag"; rc=1;;
  esac
done
exit $rc
