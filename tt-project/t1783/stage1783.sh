#!/bin/bash
# t1783, blx04 side: stage this worktree's commit 264031bf5552 (Python only against ltx-rt's tip 3dba04a274bc of task
# 1777) as tree-264031bf5552 on a lane box, with the driver, the job script, the two procs files and the clip inputs
# (CPU and disk only: no device, no lock, writes only under the lane's FastH3 folder; the box side runs at nice 19,
# idle disk class). The tree is hard-linked on the box against a tree that is already there, so only the changed
# files cross the copy queue (made from tt-project/t1777/stage1777.sh; no tasks file: job1783.sh names its tree).
# Usage: stage1783.sh <yyz2-d30u08 | yyz2-d35u02> <tree on the box to link against, under the lane folder>
#   e.g. stage1783.sh yyz2-d30u08 tree-3dba04a274bc
# Not while a device job holds the box's lock (lane rule 4). Inputs: task 1712's own (data/t1431/cases.json and
# frames/ex4-*.png), into in/t1783/: the lane's in/cases.json is another file (tt-project/t1526/cases1526.json).
# The voice recordings and the card's file are on the box already (job1783.sh names them); the last lines list them.
set -eo pipefail
# G: the worktree of task 1783 (its commits and this folder); P: its tt-project
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1783; P=$G/tt-project
S=/home/smarton/fasth3/data/split-voice/stage; CIN=/home/smarton/fasth3/data/t1431
BOX=${1:?box: yyz2-d30u08 or yyz2-d35u02}; BASE=${2:?the tree on the box to link against}
case $BOX in
yyz2-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
yyz2-d35u02) T=/mnt/raid/smarton/fasth3-d35u02 ;;
*) echo "stage: box yyz2-d30u08 or yyz2-d35u02"; exit 2 ;;
esac
case $BASE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "stage: the base tree is a folder under $T"; exit 2 ;; esac
C=$(git -C $G rev-parse --verify "264031bf5552^{commit}")
# the lane's build (job1783.sh): a29b7b89691c on yyz2-d30u08, 7521c0d87053 on yyz2-d35u02
case $BOX in yyz2-d30u08) K=a29b7b89691c ;; *) K=7521c0d87053 ;; esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
# the box's build serves the tree only if nothing but the dispatch kernel fix 7521c0d87053 lies between them
n=$(git -C $G diff --name-only $K $C -- ttnn tt_metal runtime | grep -vc '^tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp$' || true)
[ "$n" = 0 ] || { echo "stage: $C changes ttnn, tt_metal or runtime against build $K beyond the dispatch kernel fix"; exit 3; }
for f in $P/t1783/drive1783.py $P/t1783/job1783.sh $P/t1783/job1.procs $P/t1783/job2.procs $CIN/cases.json $CIN/frames/ex4-first.png $CIN/frames/ex4-last.png; do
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
rm -rf $S/in $S/bin; mkdir -p $S/in/t1783/frames $S/bin
cp $P/t1783/drive1783.py $P/t1783/job1.procs $P/t1783/job2.procs $CIN/cases.json $S/in/t1783/
cp $CIN/frames/ex4-first.png $CIN/frames/ex4-last.png $S/in/t1783/frames/
cp $P/t1783/job1783.sh $S/bin/; chmod 755 $S/bin/job1783.sh
$SSH $BOX "mkdir -p $T/in $T/bin $T/t1783/out"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
"${RS[@]}" -c --link-dest=$T/$BASE --stats $W/ $BOX:$T/tree-${C:0:12}/ | grep -E 'Total transferred file size|Number of regular files transferred|Total bytes sent'
# -c: a file the box has with the same bytes is not sent again
"${RS[@]}" -c $S/in/t1783 $BOX:$T/in/; "${RS[@]}" -c $S/bin/job1783.sh $BOX:$T/bin/
# what the box holds now (read only): tree, build, the staged files and their hashes, the model files (the card's
# and the voice recordings too), the transformer leaves in the weight cache, the lane's marker files
$SSH $BOX "cd $T && cat tree-${C:0:12}/COMMIT tree-${C:0:12}/BUILD && ls -l bin/job1783.sh in/t1783/drive1783.py in/t1783/job1.procs in/t1783/job2.procs | cut -c1-120 \
  && grep -c '^# READYA1783' in/t1783/drive1783.py \
  && nice -n 19 sha256sum in/t1783/drive1783.py in/t1783/job1.procs in/t1783/job2.procs in/t1783/cases.json in/t1783/frames/ex4-first.png in/t1783/frames/ex4-last.png tree-${C:0:12}/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-16,65-200; \
  ls -ld build-$K/build_Release/lib venv/bin/python models/minimax-h3/transformer models/minimax-h3/transformer_ref 2>&1 | cut -c1-140; \
  ls -l models/v1/v1t.safetensors models/upscaler/upscaler.safetensors models/card/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors \
    t1756/in-man/voiceA-ref-l18.wav t1756/in-man/voiceB-ref-l18.wav t1749/card.sha256 t1749/card.hdr 2>&1 | cut -c1-160; \
  ls -d cache/dit/minimax-h3/comfy_pruned_*/* cache/dit/minimax-h3/comfy_pruned_*/.*staging 2>&1 | cut -c1-160; \
  ls -d READY DONE-* HOLD NOT-USABLE USABLE 2>&1 | tr '\n' ' '; echo; df -h --output=avail $T | tail -n 1"
echo "blx04 side:"
sha256sum $P/t1783/drive1783.py $P/t1783/job1.procs $P/t1783/job2.procs $CIN/cases.json $CIN/frames/ex4-first.png $CIN/frames/ex4-last.png $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-16,65-200
