#!/bin/bash
# stage1895c.sh [OUT]: task 1895's rig on yyz2-c21u08 (lane /mnt/raid/smarton/fasth3-c21u08), after yyz2-d30u08 was
# lost (owner's word 2026-12-15, message id 6290). Two parts, CPU only, file copies, each checked by sha256:
# 1. the Python tree of commit bd5ff4ccf50e under the lane's t1847/ (what job1895.sh reads: W=$T/t1847/<T1593_TREE>),
#    made by git archive as tt-project/t1593/stage1593.sh tree does (models tests tt_py_test_utils_common conftest.py
#    pytest.ini, plus COMMIT), sent with -c --link-dest against the lane's tree-a29b7b89691c, to a .part folder that
#    is renamed once its file list hashes as here;
# 2. the kit in the lane's t1895/ (stage1895.sh's list, with box/r1895c.sh for r1895.sh). job.env is the lane's own
#    t1847/job.env, copied on the box (TT_METAL_HOME in it; never printed).
# The build stays the lane's build-a29b7b89691c, as the arm's env file names it (the frozen clips ran so).
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; R=$G/tt-project/t1895
OUT=${1:-/home/smarton/fasth3/data/flash-sol/a-fl-acceptance}
C=bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae; TR=tree-${C:0:12}
L=/home/smarton/fasth3/data/t1895/stage; B=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; K=$T/t1895
E="ssh -o BatchMode=yes -o ConnectTimeout=12"; TTP=$G/tt-project/harness/bin/ttp
lsum='find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64'
if [ ! -s $L/$TR/COMMIT ]; then
  rm -rf $L/$TR.tmp; mkdir -p $L/$TR.tmp
  git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | nice -n 19 tar -x -C $L/$TR.tmp || { echo "stage: git archive failed"; exit 1; }
  echo $C > $L/$TR.tmp/COMMIT; mv $L/$TR.tmp $L/$TR
fi
h=$(cd $L/$TR && eval "nice -n 19 $lsum")
timeout 60 $E $B "mkdir -p $T/t1847 $K/frames $K/tasks $K/jobs $K/rows && { [ -s $K/job.env ] || cp $T/t1847/job.env $K/job.env; }" || { echo "stage: no answer"; exit 1; }
if [ "$(timeout 300 $E $B "cd $T/t1847/$TR 2>/dev/null && nice -n 19 $lsum")" != "$h" ]; then
  timeout 1500 $TTP copy -- rsync -a -c --partial --delete --link-dest=$T/tree-a29b7b89691c -e "$E" $L/$TR/ $B:$T/t1847/$TR.part/ || { echo "stage: tree copy rc $?"; exit 1; }
  t=$(timeout 300 $E $B "cd $T/t1847/$TR.part && nice -n 19 $lsum")
  [ "$t" = "$h" ] || { echo "STAGE MISMATCH: tree list sha256 here $h, there $t"; exit 1; }
  timeout 60 $E $B "[ ! -e $T/t1847/$TR ] && mv $T/t1847/$TR.part $T/t1847/$TR" || { echo "stage: the tree was not renamed"; exit 1; }
fi
echo "STAGED1895 $TR: $(find $L/$TR -type f | wc -l) files, list sha256 $h equal on $B"
timeout 240 rsync -a -e "$E" $R/box/drive1895.py $R/box/job1895.sh $R/box/r1895c.sh $R/box/libs1895.sh $R/box/watch.sh $R/box/rows1895.sh $R/acc1895.py $R/RULE.json $B:$K/ || { echo "stage: kit copy rc $?"; exit 1; }
timeout 120 rsync -a -e "$E" $R/box/tasks/ $B:$K/tasks/ || { echo "stage: tasks copy rc $?"; exit 1; }
timeout 240 rsync -a -e "$E" $OUT/frames/ $B:$K/frames/ || { echo "stage: frames copy rc $?"; exit 1; }
timeout 120 rsync -a -e "$E" $OUT/cases1895.json $OUT/FIXTURES.json $OUT/MANIFEST.json $B:$K/ || { echo "stage: cases copy rc $?"; exit 1; }
here=$( (cd $R/box && sha256sum drive1895.py job1895.sh r1895c.sh libs1895.sh watch.sh rows1895.sh tasks/*.env; cd $R && sha256sum acc1895.py RULE.json; cd $OUT && sha256sum frames/*.png cases1895.json FIXTURES.json MANIFEST.json) | LC_ALL=C sort -k2)
there=$(timeout 60 $E $B "cd $K && sha256sum drive1895.py job1895.sh r1895c.sh libs1895.sh watch.sh rows1895.sh tasks/*.env acc1895.py RULE.json frames/*.png cases1895.json FIXTURES.json MANIFEST.json | LC_ALL=C sort -k2")
[ -n "$here" ] && [ "$here" = "$there" ] && echo "STAGED1895 kit: $(echo "$here" | wc -l) files match by sha256, list sha256 $(echo "$here" | sha256sum | cut -c1-64)" || { echo "STAGE MISMATCH"; diff <(echo "$here") <(echo "$there") | head; exit 1; }
