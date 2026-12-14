#!/bin/bash
# t1803, blx04 side: stage the one device job of the landing head on yyz2-d30u08 (CPU and disk only, under the lane's
# FastH3 folder): the trees of the landing head 03233f69b13d and of the ltx-rt tip 45a6056d414e it lands on (Python
# only, hard-linked on the box against tree-3eac3ce13fc9), the job script that names them, task 1783's driver
# (unchanged), job1.procs, and task 1783's cases.json and pictures. The model files and both voice recordings are on
# the box. Not while a device job holds the box's lock (lane rule 4): go1803.sh calls it under
# `ttp lock --cpu yyz2-d30u08`. Made from tt-project/t1783/stage5-1783.sh. Usage: stage1803.sh
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1803; HERE=$(cd "$(dirname "$0")" && pwd)
D=/home/smarton/fasth3/data/split-voice; S=$D/stage1803; SRC=$D/stage/in5/t1783
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; BASE=tree-3eac3ce13fc9; K=a29b7b89691c
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
for f in $HERE/drive1783.py $HERE/job1803.sh $HERE/job1.procs $HERE/job2.procs $SRC/cases.json $SRC/frames/man-first.png \
  $SRC/frames/man-last.png $SRC/frames/wom-first.png $SRC/frames/wom-last.png; do
  [ -s $f ] || { echo "stage1803: missing $f"; exit 3; }
done
cmp -s $HERE/drive1783.py $SRC/drive1783.py || { echo "stage1803: the driver is not task 1783's"; exit 3; }
# the base tree's times on every file: with equal content (-c) and equal times the box hard-links, nothing is copied
TS=$($SSH $BOX stat -c %Y $T/$BASE/pytest.ini); case $TS in ''|*[!0-9]*) echo "stage1803: no time from $T/$BASE"; exit 3 ;; esac
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
mkdir -p $S
for c in 03233f69b13d 45a6056d414e; do
  C=$(git -C $G rev-parse --verify "$c^{commit}")
  # the box's build serves the tree only if nothing but the dispatch kernel fix 7521c0d87053 lies between them
  n=$(git -C $G diff --name-only $K $C -- ttnn tt_metal runtime | grep -vc '^tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp$' || true)
  [ "$n" = 0 ] || { echo "stage1803: $C changes ttnn, tt_metal or runtime against build $K beyond the dispatch kernel fix"; exit 3; }
  grep -q "=\$T/tree-${C:0:12};" $HERE/job1803.sh || { echo "stage1803: job1803.sh does not name tree-${C:0:12}"; exit 3; }
  W=$S/tree-${C:0:12}
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $K > $W.new/BUILD; echo $C > $W.new/COMMIT; mv $W.new $W
  fi
  find $W -exec touch -h -d @$TS {} +
  "${RS[@]}" -c --link-dest=$T/$BASE --stats $W/ $BOX:$T/tree-${C:0:12}/ | grep -E 'Total transferred file size|Number of regular files transferred'
done
rm -rf $S/in $S/bin; mkdir -p $S/in/t1803 $S/bin
cp -a $SRC/cases.json $SRC/frames $S/in/t1803/; cp $HERE/drive1783.py $HERE/job1.procs $HERE/job2.procs $S/in/t1803/
cp $HERE/job1803.sh $S/bin/; chmod 755 $S/bin/job1803.sh
"${RS[@]}" -c $S/in/t1803 $BOX:$T/in/; "${RS[@]}" -c $S/bin/job1803.sh $BOX:$T/bin/
L="in/t1803/drive1783.py in/t1803/job1.procs in/t1803/job2.procs in/t1803/cases.json in/t1803/frames/man-first.png in/t1803/frames/wom-last.png bin/job1803.sh"
$SSH $BOX "cd $T && cat tree-03233f69b13d/COMMIT tree-45a6056d414e/COMMIT && nice -n 19 sha256sum $L | cut -c1-16,65-200"
echo "blx04 side:"; (cd $S && sha256sum $L | cut -c1-16,65-200)
echo "stage1803: done"
