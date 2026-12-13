#!/bin/bash
# t1769: stages the small files of the luma-stage job on yyz2-d30u08 (the tree tree-3dba04a274bc is already there):
# in/t1769 (driver, cases, the two pictures), bin/job1769.sh, tasks/t1769.env. Not while a device job holds the
# box's lock (lane rule 4): the caller checks that. stage1769.sh stage | unstage
set -u
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; C=3dba04a274bc
P=/home/smarton/fasth3/tt-metal/tt-project; S=/home/smarton/fasth3/data/luma-stages/stage; CIN=/home/smarton/fasth3/data/t1431
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
case ${1:-} in
stage)
  rm -rf $S; mkdir -p $S/in/t1769/frames $S/tasks $S/bin
  cp $P/t1769/drive1769.py $CIN/cases.json $S/in/t1769/; cp $CIN/frames/ex4-first.png $CIN/frames/ex4-last.png $S/in/t1769/frames/
  cp $P/t1769/job1769.sh $S/bin/; chmod 755 $S/bin/job1769.sh
  printf 'T1588_TREE=tree-%s\n' $C > $S/tasks/t1769.env
  $SSH $BOX "mkdir -p $T/in $T/bin $T/tasks $T/t1769/out" || exit 3
  RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
  "${RS[@]}" -c $S/in/t1769 $BOX:$T/in/ && "${RS[@]}" -c $S/bin/job1769.sh $BOX:$T/bin/ && "${RS[@]}" -c $S/tasks/t1769.env $BOX:$T/tasks/ || exit 3
  $SSH $BOX "cd $T && cat tree-$C/COMMIT tree-$C/BUILD && grep -c '^# READYA1769' in/t1769/drive1769.py \
    && nice -n 19 sha256sum in/t1769/drive1769.py in/t1769/cases.json in/t1769/frames/ex4-first.png bin/job1769.sh | cut -c1-16,65-200; \
    ls -l models/v1/v1t.safetensors models/upscaler/upscaler.safetensors 2>&1 | cut -c1-140; df -h --output=avail $T | tail -n 1"
  echo "blx04 side:"; sha256sum $S/in/t1769/drive1769.py $S/in/t1769/cases.json $S/in/t1769/frames/ex4-first.png $S/bin/job1769.sh | cut -c1-16,65-200 ;;
unstage)  # only this task's own files and folders
  $SSH $BOX "cd $T && rm -rf in/t1769 bin/job1769.sh tasks/t1769.env t1769 jobs/t1769-* && rm -f tree-$C/models/tt_dit/tests/models/minimax_h3/drive_a1769_*.py; ls -d in/t1769 t1769 bin/job1769.sh 2>&1 | cut -c1-200" ;;
*) echo "stage1769.sh stage | unstage"; exit 2 ;;
esac
