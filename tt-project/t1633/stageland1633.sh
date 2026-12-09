#!/bin/bash
# stageland1633.sh <box alias> [<commit>]: stage the landing head's tree (models, tests) on a lane box beside the
# trees already there, with the tasks/ files of the landing proof. stage1593.sh refuses this head by its build key
# (only models/ changed against tree-e6b750851e27, so build-a29b7b89691c serves it).
set -u
BOX=${1:?box alias}; C=${2:-4b4bad81c4ce}; T=/mnt/raid/smarton/fasth3-${BOX#yyz2-}
L=/home/smarton/fasth3/data/t1633/land; S=/home/smarton/fasth3/data/t1633/stage; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
full=$(git -C $L rev-parse $C) || exit 2; W=tree-${full:0:12}
if [ ! -e $S/$W/COMMIT ]; then
  rm -rf $S/$W.new; mkdir -p $S/$W.new
  git -C $L archive $full models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $S/$W.new || exit 3
  echo $full > $S/$W.new/COMMIT; mv $S/$W.new $S/$W
fi
mkdir -p $S/tasks
printf 'T1593_TREE=%s\n' $W > $S/tasks/t1633-land.env
printf 'T1593_TREE=%s\nMINIMAX_H3_AGMM_MODE=accurate\n' $W > $S/tasks/t1633-landoff.env
nice -n 19 rsync -a --partial -e "$SSH" $S/$W $BOX:$T/ || exit 4
nice -n 19 rsync -a -e "$SSH" $S/tasks/t1633-land.env $S/tasks/t1633-landoff.env $BOX:$T/tasks/ || exit 5
$SSH $BOX "cat $T/$W/COMMIT | cut -c1-12; ls $T/tasks | grep -c t1633-land; test -e $T/READY && echo READY; ls -d $T/build-a29b7b89691c"
