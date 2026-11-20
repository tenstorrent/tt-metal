#!/bin/bash
# t709: stage the head under review on blx06 for its e2e. CPU and disk only, FastH3's own folders only.
# worktrees/t708 there = a copy of #702's staged built tree (ledger #5604, ltx-rt ba46fbe2627 + f54355e39aa; the head
# changes Python under models/tt_dit only, so the build is the same) with the head's models/tt_dit written over
# it. Then every tracked file of models/, ttnn/ttnn, conftest.py and pytest.ini there is checked against the head's
# git blobs, and files the head does not track under models/tt_dit are listed. #702's tree and data are only read.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal; WT=$P/tt-project/worktrees; D=$P/tt-project/t709; R=/home/smarton/fasth3/data/t709
C=$(cat $D/COMMIT); S="ssh -o BatchMode=yes -o ConnectTimeout=20 g14blx06"
[ "$($S cat $WT/t702/T702_COMMIT)" = f54355e39aa6aa8753644b306cf8cf01d3c5c517 ] || { echo "t702 tree stamp is not f54355e39aa6"; exit 1; }
$S "mkdir -p $WT/t708 $D $R/tmp && ionice -c3 nice -n 19 rsync -a --delete --exclude=__pycache__ --exclude=T702_COMMIT \
  --exclude=T709_COMMIT --exclude='test_t70*_drive.py' $WT/t702/ $WT/t708/"
git -C $P diff --name-only --diff-filter=D f54355e39aa6 $C | $S "cd $WT/t708 && xargs -r rm -fv"
git -C $P archive $C models/tt_dit | $S "tar -x -C $WT/t708"
rsync -a --exclude='chain709.*' --exclude='*.done' --exclude=NOTES.md -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $D/ g14blx06:$D/
# check: blob ids of the head's regular files against what is on blx06
git -C $P ls-tree -r $C -- models ttnn/ttnn conftest.py pytest.ini | awk '$1 ~ /^100/ {print $3 "\t" $4}' > $D/.want
cut -f2 $D/.want | $S "cd $WT/t708 && git hash-object --no-filters --stdin-paths" | paste - <(cut -f2 $D/.want) > $D/.have
n=$(wc -l < $D/.want); if ! diff -q $D/.want $D/.have >/dev/null; then echo "tree differs from $C:"; diff $D/.want $D/.have | head; exit 1; fi
extra=$($S "cd $WT/t708 && find models/tt_dit -type f -not -path '*/__pycache__/*'" | sort | comm -23 - <(git -C $P ls-tree -r --name-only $C -- models/tt_dit | sort))
rm -f $D/.want $D/.have
[ -z "$extra" ] || { echo "files under models/tt_dit the head does not track:"; echo "$extra" | head; exit 1; }
$S "echo $C > $WT/t708/T709_COMMIT; ls -la $WT/t708/build_Release/lib/_ttnncpp.so $WT/t708/ttnn/ttnn/_ttnn.so | cut -c1-200; df -h /home | tail -1"
echo "staged: $n tracked files on blx06 match $C"
