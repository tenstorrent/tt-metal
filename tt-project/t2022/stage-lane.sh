#!/bin/bash
# t2022: the Python tree of the ltx-rt tip 02218692c3c6 for the ErosMax lane on yyz2-c21u08, hard-linked against the
# lane's tree-4f60c90b109a (two files differ), then this task's job files, job.env and a collect check (no device).
set -eo pipefail
C=02218692c3c61217d476cf28ff1419e754516cd0; D=/home/smarton/fasth3/data/t2022; W=$D/tree-${C:0:12}
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p $D/job; cp $HERE/lane2022.sh $HERE/drive2022.py $HERE/fasth3_ab.py $HERE/judge2022.py $HERE/lanechain2022.sh $D/job/
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C /home/smarton/fasth3/tt-metal archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $C > $W.new/COMMIT; mv $W.new $W
fi
$SSH $BOX "df -BM --output=avail /mnt/raid | tail -n 1; test ! -e $T/tree-${C:0:12}; test -e $T/tree-4f60c90b109a/COMMIT"
nice -n 19 rsync -rlpgoD --checksum --link-dest=$T/tree-4f60c90b109a --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" $W/ $BOX:$T/tree-${C:0:12}.new/
$SSH $BOX "mv $T/tree-${C:0:12}.new $T/tree-${C:0:12}; cat $T/tree-${C:0:12}/COMMIT; mkdir -p $T/t2022/job"
rsync -a -e "$SSH" $D/job/lane2022.sh $D/job/drive2022.py $D/job/fasth3_ab.py $BOX:$T/t2022/job/
$SSH $BOX "cp $T/t1999/job.env $T/t2022/job.env; cat $T/t2022/job.env; ls $T/t2022/job; du -sm --apparent-size $T/tree-${C:0:12} | cut -f1; diff -rq $T/tree-4f60c90b109a $T/tree-${C:0:12} | cut -c1-200; df -BM --output=avail /mnt/raid | tail -n 1; cd $T/t2022 && bash job/lane2022.sh 570 check check 2>&1 | tail -n 3"
echo STAGE-DONE
