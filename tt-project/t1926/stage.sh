#!/bin/bash
# t1926: stage the tree of the land head and the job files on yyz2-d30u08 (copies only; no device). usage: stage.sh
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$(cd $D/../.. && pwd)
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1926; C=6e3ab229be9b; L=$R/tmp/stage
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=15 $BOX)
rm -rf $L; mkdir -p $L/tree-$C
git -C $R/tmp/land archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $L/tree-$C
git -C $R/tmp/land rev-parse $C > $L/tree-$C/COMMIT
"${SSH[@]}" "mkdir -p $Q/bin $Q/out $Q/cwd $Q/home $Q/rc && { [ -s $Q/job.env ] || echo TT_METAL_HOME=$T/build-91b739f8f40b > $Q/job.env; }"
"${RS[@]}" -c --link-dest=$T/t1891/tree-5b8e5dee0004 $L/tree-$C/ $BOX:$Q/tree-$C/
"${RS[@]}" -c $D/job1926.sh $D/drive1926.py $D/enctest1926.py $BOX:$Q/bin/
"${SSH[@]}" "cut -c1-12 $Q/tree-$C/COMMIT; ls $Q $Q/bin | tr '\n' ' '; echo; cat $Q/job.env; ls $T/t1891/in | tr '\n' ' '; echo; df -h --output=avail $T | tail -1; diff -rq $Q/tree-$C $T/t1891/tree-5b8e5dee0004 | cut -c1-160 | head -12"
rm -rf $L
