#!/bin/bash
# t725: stage the landing head's Python on blx06 for its one broker job (stage720.sh's method). CPU and disk only,
# FastH3's own folders only. worktrees/t725 there = an overlay, not a tree: models/, conftest.py and pytest.ini from
# #702's staged built tree (ledger #5604, ltx-rt ba46fbe2627 + f54355e39aa) with the commit in COMMIT written over
# models/tt_dit (it changes Python under models/tt_dit only, so #702's build and kernel cache stay valid). Every
# tracked file of those paths is then checked against the commit's git blobs. #702's tree is only read.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal; WT=$P/tt-project/worktrees; D=$P/tt-project/t725; R=/home/smarton/fasth3/data/t725
C=$(cat $D/COMMIT); S="ssh -o BatchMode=yes -o ConnectTimeout=20 g14blx06"
[ "$($S cat $WT/t702/T702_COMMIT)" = f54355e39aa6aa8753644b306cf8cf01d3c5c517 ] || { echo "t702 tree stamp is not f54355e39aa6"; exit 1; }
[ -z "$(git -C $P diff --name-only f54355e39aa6 $C -- . ':!models/tt_dit')" ] || { echo "$C changes files outside models/tt_dit"; exit 1; }
$S "mkdir -p $WT/t725 $D $R/tmp && ionice -c3 nice -n 19 rsync -a --delete --exclude=__pycache__ --exclude='test_t7*_drive.py' \
  $WT/t702/models $WT/t702/conftest.py $WT/t702/pytest.ini $WT/t725/"
git -C $P diff --name-only --diff-filter=D f54355e39aa6 $C | $S "cd $WT/t725 && xargs -r rm -fv"
git -C $P archive $C models/tt_dit | $S "tar -x -C $WT/t725"
rsync -a --exclude='chain725.*' --exclude='*.log' --exclude='*.rc' --exclude='*.done' --exclude=NOTES.md -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $D/ g14blx06:$D/
# check: blob ids of the commit's regular files against what is on blx06
git -C $P ls-tree -r $C -- models conftest.py pytest.ini | awk '$1 ~ /^100/ {print $3 "\t" $4}' > $D/.want
cut -f2 $D/.want | $S "cd $WT/t725 && git hash-object --no-filters --stdin-paths" | paste - <(cut -f2 $D/.want) > $D/.have
n=$(wc -l < $D/.want); if ! diff -q $D/.want $D/.have >/dev/null; then echo "overlay differs from $C:"; diff $D/.want $D/.have | head; exit 1; fi
extra=$($S "cd $WT/t725 && find models/tt_dit -type f -not -path '*/__pycache__/*'" | sort | comm -23 - <(git -C $P ls-tree -r --name-only $C -- models/tt_dit | sort))
rm -f $D/.want $D/.have
[ -z "$extra" ] || { echo "files under models/tt_dit the commit does not track:"; echo "$extra" | head; exit 1; }
$S "echo $C > $WT/t725/T725_COMMIT; du -sh $WT/t725 | cut -f1; df -h /home | tail -1"
echo "staged: $n tracked files on blx06 match $C"
