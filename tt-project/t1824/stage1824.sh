#!/bin/bash
# t1824, blx04 side: stages the inputs of the one measure job on yyz2-d30u08. The tree and the build of task 1814
# (tree-9d749251aa44, build-a29b7b89691c) are on the box already: nothing of them is copied. Made from
# tt-project/t1814/stage1814.sh. Usage: stage1824.sh [procs file name]
set -u
HERE=$(cd "$(dirname "$0")" && pwd); PF=${1:-job.procs}
case $PF in ''|.*|*[!A-Za-z0-9_.-]*) echo "stage1824: procs file name of letters, digits, _ . and -"; exit 2 ;; esac
D=/home/smarton/fasth3/data/split-voice-newrefs; S=$D/stage1824
SRC=/home/smarton/fasth3/data/split-voice/stage/in5/t1783; SRC4=/home/smarton/fasth3/data/split-voice/stage/in/t1783
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
mkdir -p $S/in/t1824/frames $S/bin || exit 2
cp -a $SRC/cases.json $S/in/t1824/ || exit 2
cp -a $SRC/frames/man-first.png $SRC/frames/man-last.png $SRC/frames/wom-first.png $SRC/frames/wom-last.png \
  $SRC4/frames/ex4-first.png $SRC4/frames/ex4-last.png $S/in/t1824/frames/ || exit 2
cp $HERE/drive1824.py $HERE/$PF $S/in/t1824/ && cp $HERE/job1824.sh $S/bin/ || exit 2
$SSH $BOX "grep -q '^9d749251aa44' $T/tree-9d749251aa44/COMMIT && mkdir -p $T/in $T/bin $T/t1824" ||
  { echo "stage1824: tree-9d749251aa44 is not on the box, or the box does not answer"; exit 3; }
"${RS[@]}" -c $S/in/t1824 $BOX:$T/in/ || { echo "stage1824: copy of in/t1824 failed"; exit 4; }
"${RS[@]}" -c $S/bin/job1824.sh $BOX:$T/bin/ || { echo "stage1824: copy of job1824.sh failed"; exit 4; }
LIST="in/t1824/drive1824.py in/t1824/$PF in/t1824/cases.json bin/job1824.sh in/t1824/frames/ex4-first.png in/t1824/frames/ex4-last.png in/t1824/frames/man-first.png in/t1824/frames/man-last.png in/t1824/frames/wom-first.png in/t1824/frames/wom-last.png"
# the kernel marks of the shapes task 1814's job compiled on this box (same tree, same build)
$SSH $BOX "cd $T && { [ -e t1824/shapes ] || cp -a t1814/shapes t1824/shapes; } && sha256sum $LIST" > $S/box.sha256 ||
  { echo "stage1824: no hashes from the box"; exit 5; }
( cd $S && sha256sum $LIST ) > $S/here.sha256
cmp -s $S/box.sha256 $S/here.sha256 || { echo "stage1824: the box's copies differ from ours"; exit 6; }
echo "stage1824: staged on $BOX, $(wc -l < $S/here.sha256) files, hashes equal"
