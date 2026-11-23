#!/bin/bash
# t744: stage the landing e2e on blx06. CPU and disk only, FastH3's own folders only, no device.
#   worktrees/t744   the built tree of the landing head in COMMIT (build744.sh), without .git: the land arm runs it
#   worktrees/t744b  the base arm's overlay: models/, conftest.py and pytest.ini of that tree with the ltx-rt tip
#                    BASE written over models/tt_dit (head and base differ only in Python under models/tt_dit, so the
#                    head's build and kernel cache serve both)
#   tt-project/t744  this folder; data/t744  job data (tmp, jit = this build's kernel cache)
# Every tracked file of the checked paths is compared with its commit's git blob on blx06. python_env there is used
# as it is (collect744.sh checks it imports this tree); other tasks' staged trees are not touched.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal; WT=$P/tt-project/worktrees; W=$WT/t744; OB=$WT/t744b; D=$P/tt-project/t744
R=/home/smarton/fasth3/data/t744; BASE=71ca37d3a62a7328fb635868a34b3b690f4cfe8f
SSHO="ssh -o BatchMode=yes -o ConnectTimeout=20"; S="$SSHO g14blx06"
[ "$(cat $D/build744.done 2>/dev/null)" = 0 ] || { echo "build744 has not finished with rc 0"; exit 1; }
C=$(cat $D/COMMIT)
[ "$(git -C $W rev-parse HEAD)" = "$C" ] || { echo "worktree t744 is not at $C"; exit 1; }
[ -z "$(git -C $W status --porcelain --untracked-files=no --ignore-submodules=all)" ] || { echo "tracked files changed in $W"; exit 1; }
git -C $P merge-base --is-ancestor $BASE $C || { echo "$C does not sit on $BASE"; exit 1; }
[ -z "$(git -C $P diff --name-only $BASE $C -- . ':!models/tt_dit')" ] || { echo "$C changes files outside models/tt_dit"; exit 1; }
cp $D/COMMIT $W/T744_COMMIT
$S "mkdir -p $WT $D $R/tmp $R/jit"
ionice -c3 nice -n 19 rsync -a --delete --exclude=.git --exclude=__pycache__ --exclude='test_t7*_drive.py' -e "$SSHO" $W/ g14blx06:$W/
$S "mkdir -p $OB && ionice -c3 nice -n 19 rsync -a --delete --exclude=__pycache__ --exclude='test_t7*_drive.py' \
  $W/models $W/conftest.py $W/pytest.ini $OB/"
git -C $P diff --name-only --diff-filter=D $C $BASE -- models/tt_dit | $S "cd $OB && xargs -r rm -fv"
git -C $P archive $BASE models/tt_dit | $S "tar -x -C $OB"
rsync -a --exclude='chain744.*' --exclude='*.log' --exclude='*.rc' --exclude='*.done' --exclude='*.verdict' --exclude='.want' --exclude='.have' \
  -e "$SSHO" $D/ g14blx06:$D/
check() { # check <commit> <dir on blx06> <paths...>: blob ids of the commit's regular files against the files there
  local c=$1 dir=$2 n; shift 2
  git -C $P ls-tree -r $c -- "$@" | awk -F'\t' '{split($1, a, " "); if (a[1] ~ /^100/) print a[3] "\t" $2}' > $D/.want
  cut -f2 $D/.want | $S "cd $dir && git hash-object --no-filters --stdin-paths" | paste - <(cut -f2 $D/.want) > $D/.have
  n=$(wc -l < $D/.want)
  if ! diff -q $D/.want $D/.have >/dev/null; then echo "$dir differs from $c:"; diff $D/.want $D/.have | head; exit 1; fi
  extra=$($S "cd $dir && find models/tt_dit -type f -not -path '*/__pycache__/*'" | sort | comm -23 - <(git -C $P ls-tree -r --name-only $c -- models/tt_dit | sort))
  rm -f $D/.want $D/.have
  [ -z "$extra" ] || { echo "files under $dir/models/tt_dit that $c does not track:"; echo "$extra" | head; exit 1; }
  echo "staged: $n tracked files in $dir on blx06 match $c"
}
check $C $W models conftest.py pytest.ini ttnn/ttnn
check $BASE $OB models conftest.py pytest.ini
$S "echo $BASE > $OB/T744_BASE; cat $W/T744_COMMIT; ls -la $W/build_Release/lib/_ttnncpp.so $W/ttnn/ttnn/_ttnn.so | cut -c1-200; \
  du -sh $W $OB | cut -c1-120; df -h /home | tail -1"
echo staged
