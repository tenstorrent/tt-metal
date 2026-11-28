#!/bin/bash
# t871: CPU-only set-up for the blx04 device job ab871.sh. Makes, under /home/smarton/fasth3/data/t871:
#   masks/            #840's mask dumps (the same archive the exabox run gets)
#   src/<rt|c2>/      the op's test folder at ltx-rt's tip (d7b4928b5ca) and at the row-max cut (5911b3c5ec6)
#   snap/<rt|c1|c2>   one runtime root per arm (mkroot873.py): the built tree by symlinks, with the arm's kernel folder
#                     (pack/<arm>/sdpa) and test folder as real copies, the two drivers copied in
# rt = worktree t764's build (dd353bb06b04: no difference to ltx-rt's tip under ttnn or tt_metal); c1, c2 = worktree
# t871's build (commit 1's host C++; commit 2 changes kernels and the test file only). Rerun: existing parts are kept.
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t871
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels; TD=tests/nightly/blackhole/sdpa
[ -z "$(git -C $P/.. diff --stat dd353bb06b04 d7b4928b5ca -- ttnn tt_metal)" ] || { echo "t764 differs from ltx-rt's tip"; exit 1; }
[ -z "$(git -C $P/.. diff --stat b3470869ad5 5911b3c5ec6 -- ttnn tt_metal ':!'$KS)" ] || { echo "commit 2 changes host code"; exit 1; }
[ -d $R/masks ] || { mkdir $R/masks.tmp && tar xzf /home/smarton/fasth3/data/exabox/t840-prof-1127T171601/masks767.tgz -C $R/masks.tmp && mv $R/masks.tmp $R/masks; }
src() { [ -d $R/src/$1 ] || { mkdir -p $R/src/$1.tmp && git -C $P/.. archive $2 $TD | tar -x -C $R/src/$1.tmp && mv $R/src/$1.tmp $R/src/$1; }; }
src rt d7b4928b5ca; src c2 5911b3c5ec6
for a in rt c1 c2; do
  case $a in rt) W=$P/worktrees/t764; T=$R/src/rt/$TD;; *) W=$P/worktrees/t871; T=$R/src/c2/$TD;; esac
  S=$R/snap/$a
  if [ ! -d $S ]; then
    rm -rf "${S:?}.tmp"; mkdir -p $R/snap
    python3 $P/t873/mkroot873.py $W $S.tmp "$KS=$R/pack/$a/sdpa" "$TD=$T"
    cp $P/t840/test_t840_profile.py $S.tmp/$TD/test_t871_profile.py
    [ $a = rt ] || cp $P/t871/test_t871_growth.py $S.tmp/$TD/test_t871_growth.py
    mv $S.tmp $S
  fi
  echo "$a: $S kernels $(cd $S/$KS && find . -type f | sort | xargs md5sum | md5sum | cut -c1-10) tests $(ls $S/$TD | wc -l) files"
done
