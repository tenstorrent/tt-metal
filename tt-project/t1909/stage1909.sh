#!/bin/bash
# Task 1909: stage the candidate's tree and the job's files on yyz2-d30u08, all under /mnt/raid/smarton/fasth3-d30u08
# (tree-bd1364aa100a and t1909/). Copies only: no device, no broker. The saved inputs are task 1892's files that are
# on the box already (checked by sha256 against our copies).
set -eu
C=bd1364aa100a
R=/home/smarton/fasth3/tt-metal
WT=$R/tt-project/worktrees/t1909
K=$R/tt-project/t1909
L=/home/smarton/fasth3/data/t1909
BX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1909
FULL=$(git -C $WT rev-parse $C)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
mkdir -p $L
rm -rf $L/tree-$C.new $L/tree-$C
mkdir $L/tree-$C.new
git -C $WT archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $L/tree-$C.new
echo $FULL > $L/tree-$C.new/COMMIT
mv $L/tree-$C.new $L/tree-$C
(cd $L/tree-$C && find models/tt_dit -name '*.py' -type f | LC_ALL=C sort | xargs sha256sum) > $L/tree-$C.sha256
echo "tree: $(find $L/tree-$C -type f | wc -l) files, sums of $(wc -l < $L/tree-$C.sha256) files"
"${SSH[@]}" $BX "mkdir -p $Q/bin $Q/in $Q/out $Q/home $Q/cwd $Q/rc"
"${RS[@]}" -c --link-dest=$T/tree-c1386094baad $L/tree-$C/ $BX:$T/tree-$C/
"${RS[@]}" -c $K/drive1909.py $K/box/flash1909.sh $K/box/dry1909.sh $BX:$Q/bin/
"${RS[@]}" -c $L/tree-$C.sha256 $BX:$Q/
{
  echo "$(sha256sum < $K/drive1909.py | cut -c1-64)  $Q/bin/drive1909.py"
  echo "$(sha256sum < $R/tt-project/t1842/drive1842.py | cut -c1-64)  $Q/bin/drive1842.py"
  echo "$(sha256sum < $K/box/flash1909.sh | cut -c1-64)  $Q/bin/flash1909.sh"
  echo "$(sha256sum < /home/smarton/fasth3/data/t1886/edge/edge0a/par.pt | cut -c1-64)  $Q/in/edge.pt"
  echo "$(sha256sum < /home/smarton/fasth3/data/t1886/par/par0/par.pt | cut -c1-64)  $Q/in/par.pt"
} > $L/flash1909.sha256
"${RS[@]}" -c $L/flash1909.sha256 $BX:$Q/
"${SSH[@]}" $BX "set -e; cp -p $T/t1902/bin/drive1842.py $Q/bin/drive1842.py; cp -p $T/t1886/out/edge0a/ref/par.pt $Q/in/edge.pt; cp -p $T/t1886/out/par0/ref/par.pt $Q/in/par.pt; chmod +x $Q/bin/*.sh; echo TT_METAL_HOME=$T/build-a29b7b89691c > $Q/job.env; cat $T/tree-$C/COMMIT; (cd $T/tree-$C && sha256sum -c --quiet $Q/tree-$C.sha256) && sha256sum -c --quiet $Q/flash1909.sha256 && echo STAGED-OK; cmp $T/tree-$C/models/tt_dit/layers/linear.py $T/tree-c1386094baad/models/tt_dit/layers/linear.py && echo linear-same; diff -rq $T/tree-$C $T/tree-c1386094baad | cut -c1-200"
