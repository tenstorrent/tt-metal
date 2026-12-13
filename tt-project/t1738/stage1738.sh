#!/bin/bash
KEY=${T1738_KEY:-pair}  # the chain key: names the tasks file, the label and the records folder
# t1738, blx04 side: stage the pair's tree, job script, driver and tasks file on yyz2-d30u08 (CPU and disk only: no
# device, no lock, writes only under the lane's FastH3 folder). The tree is hard-linked on the box against the tip's
# tree task 1725 staged there, so only the changed files cross the copy queue.
# Usage: stage1738.sh <commit> [<build key on the box>] [<tree on the box to link against>]
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/flash-floor-79872/stage; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
C=$(git -C $G rev-parse --verify "${1:?commit}^{commit}"); K=${2:-a29b7b89691c}; BASE=${3:-t1725/tree-a03c58046a92}
case $K in *[!0-9a-f]*) echo "bad build key"; exit 2 ;; esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
# the box's build serves the tree only if nothing but the dispatch kernel fix 7521c0d87053 lies between them
n=$(git -C $G diff --name-only $K $C -- ttnn tt_metal runtime | grep -vc '^tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp$' || true)
[ "$n" = 0 ] || { echo "stage: $C changes ttnn, tt_metal or runtime against build $K beyond the dispatch kernel fix"; exit 3; }
W=$S/tree-${C:0:12}
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $K > $W.new/BUILD; echo $C > $W.new/COMMIT; mv $W.new $W
fi
# the base tree's times on every file: with equal content (-c) and equal times the box hard-links, nothing is copied
TS=$($SSH $BOX stat -c %Y $T/$BASE/pytest.ini); case $TS in ''|*[!0-9]*) echo "stage: no time from $T/$BASE"; exit 3 ;; esac
find $W -exec touch -h -d @$TS {} +
mkdir -p $S/in/t1738 $S/tasks $S/bin
cp $P/t1738/drive_flash1738.py $S/in/t1738/; cp $P/t1738/job1738.sh $S/bin/
printf 'T1588_TREE=tree-%s\nT1713_DENSE=2048\nT1713_PAD=n:0:L,b:0:L:B,c:0:B,q:0:L:P,r:0:L:P:B\n' ${C:0:12} > $S/tasks/t1738-$KEY.env
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
"${RS[@]}" -c --link-dest=$T/$BASE --stats $W/ $BOX:$T/tree-${C:0:12}/ | grep -E 'Total transferred file size|Number of regular files transferred|Total bytes sent'
"${RS[@]}" $S/in/t1738 $BOX:$T/in/; "${RS[@]}" $S/bin/job1738.sh $BOX:$T/bin/; "${RS[@]}" $S/tasks/t1738-$KEY.env $BOX:$T/tasks/
$SSH $BOX "cd $T && cat tree-${C:0:12}/COMMIT tree-${C:0:12}/BUILD && ls -l bin/job1738.sh in/t1738/drive_flash1738.py tasks/t1738-$KEY.env | cut -c1-120 && grep -c '# READY1205' in/t1738/drive_flash1738.py && ls -d DONE-check-$K && sha256sum tree-${C:0:12}/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py | cut -c1-16"
sha256sum $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py | cut -c1-16
