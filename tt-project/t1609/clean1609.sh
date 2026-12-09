#!/bin/bash
# t1609: f201 clean-up after the replay ended. Keeps bf16/ (the per-block dump the spec orders) and out/ (JSON rows).
# Refuses while the job still runs. Removes only this task's own folders, by their full names.
set -u
R=/home/smarton/fasth3-f201/t1609
ssh -o BatchMode=yes -o ConnectTimeout=10 f201 "
  cd $R || exit 1
  [ -e replay1609.rc ] || { echo 'clean1609: the job has no rc file yet, nothing removed'; exit 1; }
  rm -rf $R/site-ref $R/src $R/dev $R/cpu $R/f32 $R/__pycache__
  ls $R | tr '\n' ' '; echo; du -sh $R/bf16 $R/out; ls $R/bf16 | wc -l; df -h $R | tail -1
"
