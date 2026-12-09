#!/bin/bash
# Task 1654, blx04 side: stage the landing head's tree, the job script, the driver, the env files and the fitted
# pictures on lane yyz2-d30u08, inside FastH3's own folder only. build-a29b7b89691c is there already; the base tree
# (tree-a3bcb6465a02, task 1633's landing, the ltx-rt tip) was taken away by its task, so it is staged here too. undo1654.sh removes what this adds.
#   stage1654.sh <commit> [<commit> ...]   (the base and the head)
set -eu
P=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1654; D=$P/tt-project/t1654
L=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; G=/home/smarton/fasth3/data/t1654/stage
F=/home/smarton/fasth3/data/t1622/frames
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
[ $# -ge 1 ] || { echo "stage1654.sh <commit> [<commit> ...]"; exit 2; }
mkdir -p $G; TREES=""
for C in "$@"; do
  FULL=$(git -C $P rev-parse "$C^{commit}"); H=tree-${FULL:0:12}; TREES="$TREES $H"
  rm -rf $G/$H.new
  if [ ! -s $G/$H/COMMIT ]; then
    mkdir -p $G/$H.new
    git -C $P archive $FULL models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $G/$H.new
    echo $FULL > $G/$H.new/COMMIT; mv $G/$H.new $G/$H
  fi
  nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$S" $G/$H $L:$T/
done
nice -n 19 rsync -a -e "$S" $D/lane/job1654.sh $L:$T/bin/
nice -n 19 rsync -a -e "$S" $D/lane/drive_flash1654.py $L:$T/in/
nice -n 19 rsync -a -e "$S" $D/lane/t1654-base.env $D/lane/t1654-base-off.env $D/lane/t1654-head.env $L:$T/tasks/
nice -n 19 rsync -a -e "$S" $F/ex4-first-z768x1344.png $F/ex4-last-z768x1344.png $L:$T/in/frames/
$S $L "cd $T/in/frames && for k in first last; do [ -e ex4-\$k-z1344x768.png ] || cp -p ex4-\$k.png ex4-\$k-z1344x768.png; done; sha256sum ex4-*.png | cut -c1-16,65-; for h in $TREES; do cat $T/\$h/COMMIT; done; ls $T/bin/job1654.sh $T/in/drive_flash1654.py $T/tasks/t1654-*.env"
