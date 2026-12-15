#!/bin/bash
# t1925: stage the trees and the job files on yyz2-d30u08 under /mnt/raid/smarton/fasth3-d30u08/t1925 (CPU and files
# only; nothing opens a device). Trees go with --link-dest against task 1916's tree on the box.
# usage: stage.sh <sha12>...
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$(cd $D/../.. && pwd)
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1925; L=/home/smarton/fasth3/data/t1925
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=15 $BOX)
mkdir -p $L
"${SSH[@]}" "mkdir -p $Q/bin $Q/out $Q/cwd $Q/home $Q/rc && { [ -e $Q/in ] || cp -al $T/t1916/in $Q/in; } && { [ -s $Q/job.env ] || echo TT_METAL_HOME=$T/build-91b739f8f40b > $Q/job.env; }"
for C in "$@"; do
  rm -rf $L/tree-$C; mkdir -p $L/tree-$C
  git -C $R archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $L/tree-$C
  git -C $R rev-parse $C > $L/tree-$C/COMMIT
  "${RS[@]}" -c --link-dest=$T/t1916/tree-03e000630779 $L/tree-$C/ $BOX:$Q/tree-$C/
  "${SSH[@]}" "cut -c1-12 $Q/tree-$C/COMMIT; ls $Q/tree-$C | tr '\n' ' '"; echo
  rm -rf $L/tree-$C
done
"${RS[@]}" -c $D/job1925.sh $D/drive1908.py $D/jobt1925.sh $D/time1925.py $BOX:$Q/bin/ 2> /dev/null || "${RS[@]}" -c $D/job1925.sh $D/drive1908.py $BOX:$Q/bin/
"${SSH[@]}" "ls $Q $Q/bin $Q/in | tr '\n' ' '; cat $Q/job.env"
