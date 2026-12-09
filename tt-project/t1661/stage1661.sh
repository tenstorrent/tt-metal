#!/bin/bash
# stage1661.sh <box alias> <commit> [<tree on the lane to start from>]: stage the land head's tree (models, tests) on
# a lane box, with this task's job scripts and tasks/ files. The link to the lanes is slow (about 0.4 MB/s), so the
# tree is made there as hard links of a tree the lane has, only the files that differ are sent (rsync renames each
# into place, so the old tree keeps its own), and the whole tree is compared by hash before it gets its name (the
# file BUILD, which a lane tree may carry to name its build, is left out of the hash).
# build-a29b7b89691c serves it: only models/ differs.
set -u
BOX=${1:?box alias}; C=${2:?commit}; FROM=${3:-tree-c1c2bd5c8ad3}; T=/mnt/raid/smarton/fasth3-${BOX#yyz2-}
L=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1661; H=/home/smarton/fasth3/tt-metal/tt-project/t1661
S=/home/smarton/fasth3/data/t1661/stage; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
PATHS="models tests tt_py_test_utils_common conftest.py pytest.ini"
full=$(git -C $L rev-parse $C) || exit 2; W=tree-${full:0:12}
if [ ! -e $S/$W/COMMIT ]; then
  rm -rf $S/$W.new; mkdir -p $S/$W.new
  git -C $L archive $full $PATHS | tar -x -C $S/$W.new || exit 3
  echo $full > $S/$W.new/COMMIT; mv $S/$W.new $S/$W
fi
sum() { echo "cd $1 && find . -type f ! -path ./BUILD | LC_ALL=C sort | xargs -d '\\n' sha256sum | sha256sum | cut -c1-16"; }
want=$(bash -c "$(sum $S/$W)")
mkdir -p $S/tasks
printf 'T1593_TREE=%s\nT1661_WARM_RUNGS=73728,77824,82688\n' $W > $S/tasks/t1661-warm.env
# the pins pairs, both arms in one process (one model load a job): the transformer is built to pin the rows of both
# rungs, a clip named -b runs those pins, any other clip keeps the tree's gate (the table on these canvases)
printf 'T1593_TREE=%s\nT1661_BAL_RUNGS=77824,82688\n' $W > $S/tasks/t1661-arms.env
if [ "$($SSH $BOX "test -e $T/$W/COMMIT && { $(sum $T/$W); }")" != "$want" ]; then
  from=$($SSH $BOX "cat $T/$FROM/COMMIT") || exit 4
  [ -z "$(git -C $L diff --name-only --diff-filter=D $from $full -- $PATHS)" ] || { echo "a file was deleted since $FROM"; exit 4; }
  { echo COMMIT; git -C $L diff --name-only $from $full -- $PATHS; } > $S/$W.files
  $SSH $BOX "rm -rf $T/$W $T/$W.new && cp -al $T/$FROM $T/$W.new" || exit 4
  nice -n 19 rsync -a --files-from=$S/$W.files -e "$SSH" $S/$W/ $BOX:$T/$W.new/ || exit 4
  got=$($SSH $BOX "$(sum $T/$W.new)")
  [ "$got" = "$want" ] || { echo "the tree on $BOX reads $got, here $want: not named"; exit 4; }
  $SSH $BOX "mv $T/$W.new $T/$W" || exit 4
fi
nice -n 19 rsync -a -e "$SSH" $S/tasks/t1661-warm.env $S/tasks/t1661-arms.env $BOX:$T/tasks/ || exit 5
# the driver and job body land under new/: the chain moves them into place under the lane's lock, with no job running
$SSH $BOX "mkdir -p $T/t1661/new" && nice -n 19 rsync -a -e "$SSH" $H/drive_flash1661.py $H/job1661.sh $BOX:$T/t1661/new/ || exit 6
$SSH $BOX "echo STAGED $W \$(cut -c1-12 $T/$W/COMMIT) tree=$want; ls $T/tasks | grep -c t1661-warm; test -e $T/READY && echo READY; ls -d $T/build-a29b7b89691c; ls $T/t1661/new | tr '\n' ' '; grep -c 'trace_audio = False' $T/t1661/new/drive_flash1661.py"
