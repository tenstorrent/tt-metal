#!/bin/bash
# chains1427.sh: task #1427's two scene chains (hh: the hedgehog prompt as text alone; mo: the tracking-shot prompt).
# One job a scene: arms D (dense, eu), L (the tree's default low-res first 2, lr) and T (3 small + 1 refine, 2e) on
# seeds 44, 42, 43, each arm's seed-44 clip first (the cold one, kept out of the seconds). Both jobs take their
# place in blx04's line at once (the broker runs one at a time, first in, first out); run1427.sh's guard keeps the
# second from opening the device after a failed test of the first. After a scene's chain its CPU post step runs
# (post1427.sh, one at a time, through harness/bin/fasth3-cpu) when that script is ready. all.done is written last.
D=$(cd "$(dirname "$0")" && pwd); O=/home/smarton/fasth3/data/t1427/out; H=/home/smarton/fasth3/tt-metal/tt-project/harness
rm -f $D/all.done
plan() { local p= s; for s in 44 42 43; do p="$p,${1}t-10-f4-eu-s$s,${1}t-10-f4-lr-s$s,${1}t-10-f3r1-2e-s$s"; done; echo "${p#,}"; }
scene() {
  bash $D/chain1427.sh $1 $1 "$(plan $1)" - 2 || true
  if ls $O/$1/$1-*.json > /dev/null 2>&1 && grep -q '^# READY1427' $D/post1427.sh 2>/dev/null; then
    flock $D/post.lock $H/bin/fasth3-cpu bash $D/post1427.sh $1 > $D/post-$1.log 2>&1; echo $? > $D/post-$1.done
  else
    echo "no post step for $1: no clip kept or post1427.sh not ready" >> $D/$1.log
  fi
}
scene hh & a=$!
sleep 45
scene mo & b=$!
wait $a $b
echo "hh=$(cat $D/hh.done 2>/dev/null) mo=$(cat $D/mo.done 2>/dev/null) post-hh=$(cat $D/post-hh.done 2>/dev/null) post-mo=$(cat $D/post-mo.done 2>/dev/null)" > $D/all.done
