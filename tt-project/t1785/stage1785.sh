#!/bin/bash
# t1785, blx04 side: stage the ltx-rt tip b5fe2096ada7 (Python only) as tree-b5fe2096ada7 on yyz2-d30u08, hard-linked
# against tree-3dba04a274bc there (only changed files cross the copy queue), with the driver, the prompt and the job
# script (from t1777/stage1777.sh). CPU and disk only: no device, no lock; writes only under the lane's FastH3 folder.
# Not while a device job holds the box's lock (lane rule 4).
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/ref-cells-base/stage; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; BASE=tree-3dba04a274bc
C=$(git -C $G rev-parse --verify "b5fe2096ada706eced0d9bc35c2eb67fbb1c204b^{commit}"); K=a29b7b89691c
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
# the box's build serves the tree only if nothing but the dispatch kernel fix lies between them
n=$(git -C $G diff --name-only $K $C -- ttnn tt_metal runtime | grep -vc '^tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp$' || true)
[ "$n" = 0 ] || { echo "stage: $C changes ttnn, tt_metal or runtime against build $K beyond the dispatch kernel fix"; exit 3; }
for f in $P/t1785/drive1785.py $P/t1785/job1785.sh $P/t1785/prompt.txt; do [ -s $f ] || { echo "stage: missing $f"; exit 3; }; done
W=$S/tree-${C:0:12}
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $K > $W.new/BUILD; echo $C > $W.new/COMMIT; mv $W.new $W
fi
TS=$($SSH $BOX stat -c %Y $T/$BASE/pytest.ini); case $TS in ''|*[!0-9]*) echo "stage: no time from $T/$BASE"; exit 3 ;; esac
find $W -exec touch -h -d @$TS {} +
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
"${RS[@]}" -c --link-dest=$T/$BASE --stats $W/ $BOX:$T/tree-${C:0:12}/ | grep -E "files transferred|Total transferred file size|Number of files:" | cut -c1-120
$SSH $BOX "mkdir -p $T/in/t1785 $T/t1785/out"
"${RS[@]}" $P/t1785/drive1785.py $P/t1785/prompt.txt $BOX:$T/in/t1785/
"${RS[@]}" $P/t1785/job1785.sh $BOX:$T/bin/
$SSH $BOX "cat $T/tree-${C:0:12}/COMMIT; ls $T/in/t1785 $T/bin/job1785.sh | tr '\n' ' '; du -sh --apparent-size $T/tree-${C:0:12} | cut -f1"
echo "STAGED tree-${C:0:12} on $BOX"
