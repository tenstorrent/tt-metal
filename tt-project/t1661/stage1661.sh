#!/bin/bash
# stage1661.sh <box alias> <commit>: stage the land head's tree (models, tests) on a lane box beside the trees already
# there (only models/ changed against tree-c1c2bd5c8ad3, so build-a29b7b89691c serves it), with this task's job
# scripts and tasks/ files. As 1633's stageland1633.sh.
set -u
BOX=${1:?box alias}; C=${2:?commit}; T=/mnt/raid/smarton/fasth3-${BOX#yyz2-}
L=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1661; H=/home/smarton/fasth3/tt-metal/tt-project/t1661
S=/home/smarton/fasth3/data/t1661/stage; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
full=$(git -C $L rev-parse $C) || exit 2; W=tree-${full:0:12}
if [ ! -e $S/$W/COMMIT ]; then
  rm -rf $S/$W.new; mkdir -p $S/$W.new
  git -C $L archive $full models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $S/$W.new || exit 3
  echo $full > $S/$W.new/COMMIT; mv $S/$W.new $S/$W
fi
mkdir -p $S/tasks
printf 'T1593_TREE=%s\nT1661_WARM_RUNGS=73728,77824\n' $W > $S/tasks/t1661-warm.env
printf 'T1593_TREE=%s\nT1661_WARM_RUNGS=82688\n' $W > $S/tasks/t1661-warm82.env
# files equal to the tree already on the lane are linked from it, not sent again
nice -n 19 rsync -a -c --partial --link-dest=$T/${3:-tree-c1c2bd5c8ad3} -e "$SSH" $S/$W $BOX:$T/ || exit 4
nice -n 19 rsync -a -e "$SSH" $S/tasks/t1661-warm.env $S/tasks/t1661-warm82.env $BOX:$T/tasks/ || exit 5
$SSH $BOX "mkdir -p $T/t1661" && nice -n 19 rsync -a -e "$SSH" $H/drive_flash1661.py $H/job1661.sh $BOX:$T/t1661/ || exit 6
$SSH $BOX "cat $T/$W/COMMIT | cut -c1-12; ls $T/tasks | grep -c t1661-warm; test -e $T/READY && echo READY; ls -d $T/build-a29b7b89691c; ls $T/t1661 | tr '\n' ' '; cd $T/$W && sha256sum models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py | cut -c1-16 | tr '\n' ' '"
