#!/bin/bash
# t1814, blx04 side: stage the one device job of the landing head on yyz2-d30u08 (CPU and disk only, under the lane's
# FastH3 folder): the tree of the landing head 9d749251aa44 (Python only, hard-linked on the box against task 1803's
# tree-03233f69b13d), the job script that names it, the driver (task 1783's plus the timed warm_split_voice call),
# job.procs, and task 1783's cases.json and pictures. The model files and the voice recording are on the box. The
# kernel marks of task 1803 are copied to t1814/shapes (the driver's deadline check reads them; 1803's stay as they are).
# Not while a device job holds the box's lock (lane rule 4): go1814.sh calls it under `ttp lock --cpu yyz2-d30u08`.
# Made from tt-project/t1803/stage1803.sh. Usage: stage1814.sh
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1814; HERE=$(cd "$(dirname "$0")" && pwd)
D=/home/smarton/fasth3/data/split-voice-warmup; S=$D/stage1814; SRC=/home/smarton/fasth3/data/split-voice/stage/in5/t1783
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; BASE=tree-03233f69b13d; K=a29b7b89691c
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
for f in $HERE/drive1814.py $HERE/job1814.sh $HERE/job.procs $SRC/cases.json $SRC/frames/man-first.png \
  $SRC/frames/man-last.png; do
  [ -s $f ] || { echo "stage1814: missing $f"; exit 3; }
done
# the base tree's times on every file: with equal content (-c) and equal times the box hard-links, nothing is copied
TS=$($SSH $BOX stat -c %Y $T/$BASE/pytest.ini); case $TS in ''|*[!0-9]*) echo "stage1814: no time from $T/$BASE"; exit 3 ;; esac
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
mkdir -p $S
for c in 9d749251aa44; do
  C=$(git -C $G rev-parse --verify "$c^{commit}")
  # the box's build serves the tree only if nothing but the dispatch kernel fix 7521c0d87053 lies between them
  n=$(git -C $G diff --name-only $K $C -- ttnn tt_metal runtime | grep -vc '^tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp$' || true)
  [ "$n" = 0 ] || { echo "stage1814: $C changes ttnn, tt_metal or runtime against build $K beyond the dispatch kernel fix"; exit 3; }
  grep -q "=\$T/tree-${C:0:12};" $HERE/job1814.sh || { echo "stage1814: job1814.sh does not name tree-${C:0:12}"; exit 3; }
  W=$S/tree-${C:0:12}
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $K > $W.new/BUILD; echo $C > $W.new/COMMIT; mv $W.new $W
  fi
  find $W -exec touch -h -d @$TS {} +
  "${RS[@]}" -c --link-dest=$T/$BASE --stats $W/ $BOX:$T/tree-${C:0:12}/ | grep -E 'Total transferred file size|Number of regular files transferred'
done
rm -rf $S/in $S/bin; mkdir -p $S/in/t1814 $S/bin
cp -a $SRC/cases.json $SRC/frames $S/in/t1814/; cp $HERE/drive1814.py $HERE/job.procs $S/in/t1814/
cp $HERE/job1814.sh $S/bin/; chmod 755 $S/bin/job1814.sh
"${RS[@]}" -c $S/in/t1814 $BOX:$T/in/; "${RS[@]}" -c $S/bin/job1814.sh $BOX:$T/bin/
L="in/t1814/drive1814.py in/t1814/job.procs in/t1814/cases.json in/t1814/frames/man-first.png bin/job1814.sh"
$SSH $BOX "cd $T && mkdir -p t1814 && { [ -e t1814/shapes ] || cp -a t1803/shapes t1814/shapes; } && ls t1814/shapes | wc -l && cat tree-9d749251aa44/COMMIT && nice -n 19 sha256sum $L | cut -c1-16,65-200"
echo "blx04 side:"; (cd $S && sha256sum $L | cut -c1-16,65-200)
echo "stage1814: done"
