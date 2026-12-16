#!/bin/bash
# Task 1942: set up the job folder of the leaf-build step on yyz2-c21u08 (own folder /mnt/raid/smarton/fasth3-c21u08/t1942),
# a copy of task 1936's kit (job1936c.sh, c21b.env, in/) with only the folder and the raw-weights path changed.
# Runs on the box; reads task 1936's folder, writes only to t1942 and its own kernel cache copy. Disk and CPU only.
set -e
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1942; O=$T/t1936
mkdir -p $Q/bin $Q/env $Q/in $Q/jobs $Q/out $Q/home $Q/tmp $Q/cache
cp -n $O/in/* $Q/in/
sed 's#/mnt/raid/smarton/fasth3-t1936/v1t.safetensors#/mnt/raid/smarton/fasth3-t1942/v1t.safetensors#' $O/env/c21b.env > $Q/env/c21b.env
sed -e 's#\$T/t1936)#$T/t1942)#' -e 's#/mnt/raid/smarton/fasth3-t1936/v1t.safetensors#/mnt/raid/smarton/fasth3-t1942/v1t.safetensors#' -e 's/job1936c/job1942c/g' $O/bin/job1936c.sh > $Q/bin/job1942c.sh
cp $O/job.env $Q/job.env
[ -e $Q/cache/jit-f1d42f712847 ] || cp -a $O/cache/jit-f1d42f712847 $Q/cache/jit-f1d42f712847
grep -n 't1936\|1936' $Q/bin/job1942c.sh $Q/env/c21b.env | cut -c1-160 || true
