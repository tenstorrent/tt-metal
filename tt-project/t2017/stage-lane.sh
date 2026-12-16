#!/bin/bash
# t2017: the Python tree of the ltx-rt tip for the ErosMax lane on yyz2-c21u08, hard-linked against the lane's tree.
set -eo pipefail
C=4f60c90b109a0825bbdf2ab5224979ab7bc3fd1d; W=/home/smarton/fasth3/data/t2017/tree-${C:0:12}
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C /home/smarton/fasth3/tt-metal archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $C > $W.new/COMMIT; mv $W.new $W
fi
$SSH $BOX "df -BM --output=avail /mnt/raid | tail -n 1; test ! -e $T/tree-${C:0:12}"
nice -n 19 rsync -rlpgoD --checksum --link-dest=$T/tree-b8e76868a126 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" $W/ $BOX:$T/tree-${C:0:12}.new/
$SSH $BOX "mv $T/tree-${C:0:12}.new $T/tree-${C:0:12}; cat $T/tree-${C:0:12}/COMMIT; df -BM --output=avail /mnt/raid | tail -n 1; mkdir -p $T/t2017/job; cat $T/t1999/job.env"
echo STAGE-DONE
