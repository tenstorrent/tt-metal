#!/bin/bash
# chain1843.sh: on yyz2-d30u08, task 1843: setup, then the authors' bf16 control (CPUs 8-31) and the fp32 block run
# (CPUs 32-55) side by side, CPU only, nice 19. Each writes <mode>.log and <mode>.rc; the bf16 compare runs when it ends.
T=/mnt/raid/smarton/fasth3-t1843; cd $T || exit 3
bash bin1843/job1843.sh setup > setup.log 2>&1; rc=$?; echo $rc > setup.rc; [ $rc = 0 ] || exit $rc
for m in bf16 blocks; do
  ( bash bin1843/job1843.sh $m > $m.log 2>&1; echo $? > $m.rc
    [ $m = bf16 ] && nice -n 19 venv/bin/python -I bin1843/cmpref1843.py ref-text-s42-fp32 ref-text-s42-bf16 > cmp-bf16.log 2>&1 ) &
done
wait
