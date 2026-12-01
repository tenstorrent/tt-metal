#!/bin/bash
# A/B on the same chip: alternates HEAD (git) and the working-tree op for the given cases, N rounds.
# usage: N=3 ab.sh <case>...
cd /localdev/ipotkonjak/gen-conv2d/tt-metal
D=ttnn/ttnn/operations/gen_conv2d; T=$D/perf_experiments/_p4_tools; S=/tmp/p4_ab_save
FILES=$(git diff --name-only -- $D/*.py $D/kernels; git ls-files --others --exclude-standard $D/kernels)
rm -rf $S; mkdir -p $S; for f in $FILES; do mkdir -p $S/$(dirname $f); cp $f $S/$f; done
head_on() { for f in $FILES; do if git cat-file -e HEAD:$f 2>/dev/null; then git show HEAD:$f > $f; else rm -f $f; fi; done; }
cand_on() { for f in $FILES; do cp $S/$f $f; done; }
trap cand_on EXIT
for i in $(seq ${N:-3}); do
  head_on; for c in "$@"; do echo "HEAD $($T/prof.sh $c | grep conv2d)"; done
  cand_on; for c in "$@"; do echo "CAND $($T/prof.sh $c | grep conv2d)"; done
done
