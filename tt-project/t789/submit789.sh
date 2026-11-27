#!/bin/bash
# submit789.sh: submits t789's two batched exabox runs through tt-project/exabox/submit.sh, one after the other
# (the wrapper takes the exabox lock per call), and records "<tag> <run>" lines in $S for wait789.sh.
# Run it detached (a new tree's sync alone can pass 5 min):
#   ttp detach sub789 --idle-ok "waits on the exabox wrapper" -- tt-project/t789/submit789.sh
# A tag already in $S is not submitted again. Each call's output: $D/sub-<tag>.log.
cd /home/smarton/fasth3/tt-metal || exit 2
X=tt-project/exabox/submit.sh; T=tt-project/t789; D=/home/smarton/fasth3/data/t789; S=$D/exa.runs
mkdir -p $D; touch $S; rm -f $D/exa.submitted; trap 'date -u "+%F %T UTC" > $D/exa.submitted' EXIT
sub() {  # <tag> <worktree> <node> <repeat> <purpose> <K=V>...
  local tag=$1 w=$2 node=$3 rep=$4 purpose=$5 envs=() e run rc; shift 5
  if grep -q "^$tag " $S; then echo "[t789] $tag already submitted: $(grep "^$tag " $S)"; return 0; fi
  for e in "$@"; do envs+=(--env "$e"); done
  $X $w $T/h3-789.sh --with $T/test_t789_drive.py "${envs[@]}" --node $node --time 10 --repeat $rep --wait-node 60 \
    --name t789-$tag --purpose "$purpose" 2>&1 | tee $D/sub-$tag.log; rc=${PIPESTATUS[0]}
  run=$(sed -n 's/^run=//p' $D/sub-$tag.log | tail -1)
  [ -n "$run" ] || { echo "[t789] $tag: no run name (submit rc $rc)"; return 1; }
  echo "$tag $run" >> $S
}
rc=0
# Arms (test_t789_drive.py): k first forwards at 672x384; -2 and -1 leave 2 and 1 full-resolution forwards;
# @2/3 is an 896x512 first pass (0.46 MP: inside the 0.4-0.6 MP of the 10Eros-Max card, msg 1075).
KS=0,1,2,-2,-1,2@2/3,-2@2/3
sub a158 tt-project/worktrees/t789 bh-glx-120-a07u08 7 \
  "t789 low-res first steps spike: 6 s dense, k=0/1/2 and late hand-offs, then an 896x512 first pass, 5 seeds, 8 and 4 forwards" \
  T789_FRAMES=158 T789_ARM=dense T789_FORWARDS=8,4 T789_KS=$KS T789_SEEDS=5 || rc=1
sub b243 /home/smarton/fasth3/data/t789/t789b bh-glx-120-a07u02 8 \
  "t789 low-res first steps: 10 s Sol rows, k=0/1/2 and late hand-offs, then an 896x512 first pass, 3 seeds, 4 and 8 forwards" \
  T789_FRAMES=243 T789_ARM=sol T789_FORWARDS=4,8 T789_KS=$KS T789_SEEDS=3 || rc=1
exit $rc
