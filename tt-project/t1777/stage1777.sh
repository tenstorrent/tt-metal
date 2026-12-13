#!/bin/bash
# t1777, blx04 side: stage ltx-rt commit 3dba04a274bc (the tip; Python only) as tree-3dba04a274bc on a lane box, with
# the driver, the job script, the tasks file and the clip inputs (CPU and disk only: no device, no lock, writes only
# under the lane's FastH3 folder; the box side runs at nice 19, idle disk class). The tree is hard-linked on the box
# against a tree that is already there, so only the changed files cross the copy queue (made from t1738/stage1738.sh).
# Usage: stage1777.sh <yyz2-d30u08 | yyz2-d35u02> <tree on the box to link against, under the lane folder>
#   e.g. stage1777.sh yyz2-d35u02 tree-a03c58046a92     stage1777.sh yyz2-d30u08 t1725/tree-a03c58046a92
# Not while a device job holds the box's lock (lane rule 4). Inputs: task 1712's own (data/t1431/cases.json and
# frames/ex4-*.png), into in/t1777/: the lane's in/cases.json is another file (tt-project/t1526/cases1526.json).
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/stream-2p2/stage; CIN=/home/smarton/fasth3/data/t1431
BOX=${1:?box: yyz2-d30u08 or yyz2-d35u02}; BASE=${2:?the tree on the box to link against}
case $BOX in
yyz2-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
yyz2-d35u02) T=/mnt/raid/smarton/fasth3-d35u02 ;;
*) echo "stage: box yyz2-d30u08 or yyz2-d35u02"; exit 2 ;;
esac
case $BASE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "stage: the base tree is a folder under $T"; exit 2 ;; esac
C=$(git -C $G rev-parse --verify "3dba04a274bc^{commit}")
# the lane's build (job1777.sh): a29b7b89691c on yyz2-d30u08, 7521c0d87053 on yyz2-d35u02
case $BOX in yyz2-d30u08) K=a29b7b89691c ;; *) K=7521c0d87053 ;; esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
# the box's build serves the tree only if nothing but the dispatch kernel fix 7521c0d87053 lies between them
n=$(git -C $G diff --name-only $K $C -- ttnn tt_metal runtime | grep -vc '^tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp$' || true)
[ "$n" = 0 ] || { echo "stage: $C changes ttnn, tt_metal or runtime against build $K beyond the dispatch kernel fix"; exit 3; }
for f in $P/t1777/drive1777.py $P/t1777/job1777.sh $CIN/cases.json $CIN/frames/ex4-first.png $CIN/frames/ex4-last.png; do
  [ -s $f ] || { echo "stage: missing $f"; exit 3; }
done
W=$S/tree-${C:0:12}
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $K > $W.new/BUILD; echo $C > $W.new/COMMIT; mv $W.new $W
fi
echo $K > $W/BUILD  # per box, on every call
# the base tree's times on every file: with equal content (-c) and equal times the box hard-links, nothing is copied
TS=$($SSH $BOX stat -c %Y $T/$BASE/pytest.ini); case $TS in ''|*[!0-9]*) echo "stage: no time from $T/$BASE"; exit 3 ;; esac
find $W -exec touch -h -d @$TS {} +
rm -rf $S/in $S/bin $S/tasks; mkdir -p $S/in/t1777/frames $S/tasks $S/bin
cp $P/t1777/drive1777.py $CIN/cases.json $S/in/t1777/; cp $CIN/frames/ex4-first.png $CIN/frames/ex4-last.png $S/in/t1777/frames/
cp $P/t1777/job1777.sh $S/bin/; chmod 755 $S/bin/job1777.sh
printf 'T1588_TREE=tree-%s\n' ${C:0:12} > $S/tasks/t1777.env
$SSH $BOX "mkdir -p $T/in $T/bin $T/tasks $T/t1777/out"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
"${RS[@]}" -c --link-dest=$T/$BASE --stats $W/ $BOX:$T/tree-${C:0:12}/ | grep -E 'Total transferred file size|Number of regular files transferred|Total bytes sent'
# -c: a file the box has with the same bytes is not sent again
"${RS[@]}" -c $S/in/t1777 $BOX:$T/in/; "${RS[@]}" -c $S/bin/job1777.sh $BOX:$T/bin/; "${RS[@]}" -c $S/tasks/t1777.env $BOX:$T/tasks/
# what the box holds now (read only): tree, build, the staged files and their hashes, the model files, the
# transformer leaves in the weight cache, the lane's marker files
$SSH $BOX "cd $T && cat tree-${C:0:12}/COMMIT tree-${C:0:12}/BUILD && ls -l bin/job1777.sh in/t1777/drive1777.py tasks/t1777.env | cut -c1-120 \
  && grep -c '^# READYA1777' in/t1777/drive1777.py \
  && nice -n 19 sha256sum in/t1777/drive1777.py in/t1777/cases.json in/t1777/frames/ex4-first.png in/t1777/frames/ex4-last.png tree-${C:0:12}/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-16,65-200; \
  ls -ld build-$K/build_Release/lib venv/bin/python models/minimax-h3/transformer 2>&1 | cut -c1-140; \
  ls -l models/v1/v1t.safetensors models/v1/v1tm025.safetensors models/upscaler/upscaler.safetensors 2>&1 | cut -c1-140; \
  ls -d cache/dit/minimax-h3/comfy_pruned_*/* cache/dit/minimax-h3/comfy_pruned_*/.*staging 2>&1 | cut -c1-160; \
  ls -d DONE-* HOLD NOT-USABLE USABLE 2>&1 | tr '\n' ' '; echo; df -h --output=avail $T | tail -n 1"
echo "blx04 side:"
sha256sum $P/t1777/drive1777.py $CIN/cases.json $CIN/frames/ex4-first.png $CIN/frames/ex4-last.png $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-16,65-200
