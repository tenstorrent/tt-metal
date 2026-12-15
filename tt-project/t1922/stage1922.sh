#!/bin/bash
# Task 1922: stages its job kit on yyz2-d30u08 (CPU only, no device) in task 1918's folder there (machine ledger
# #10658): the driver and job script of this task and the sums list the job checks before it opens anything. The
# inputs are task 1918's ex1 start picture and prompt, as they are on the box. Nothing of tasks 1918 and 1919 there
# (drivers, job scripts, sums lists, inputs, clips) is changed. May be run again.
set -eu
R=/home/smarton/fasth3/tt-metal
K=$R/tt-project/t1922
K8=$R/tt-project/t1918
BX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1918
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
RS=(ttp copy -- rsync -a -c --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
s() { sha256sum < "$1" | cut -c1-64; }
ttp occupancy $BX --step test > /dev/null || { echo "stage1922: occupancy says stay off $BX"; exit 75; }
"${RS[@]}" $K/drive1922.py $K/box/job1922.sh $BX:$Q/bin/
"${SSH[@]}" $BX "sha256sum $Q/in/ex1-first.png $Q/in/ex1-prompt.txt" > $K/box.sha256.new
mv $K/box.sha256.new $K/box.sha256
cat $K/box.sha256
for f in $Q/in/ex1-first.png $Q/in/ex1-prompt.txt; do # the files the jobs of tasks 1918 and 1919 read
  [ "$(grep "  $f\$" $K/box.sha256 | cut -c1-64)" = "$(grep "  $f\$" $K8/job1918.sha256 | cut -c1-64)" ] || { echo "stage1922: $f differs from task 1918's sums list"; exit 3; }
done
{
  echo "$(s $K/drive1922.py)  $Q/bin/drive1922.py"
  echo "$(s $K/box/job1922.sh)  $Q/bin/job1922.sh"
  grep -E '^[0-9a-f]{64}  /' $K/box.sha256
} > $K/job1922.sha256
"${RS[@]}" $K/job1922.sha256 $BX:$Q/
"${SSH[@]}" $BX "sha256sum -c --quiet $Q/job1922.sha256 && echo SUMS-OK-ON-THE-BOX && test -s $Q/job.env && ls $Q/bin $Q/in | tr '\n' ' '"
echo
echo "STAGED: $Q (tree $T/tree-c1386094baad, build $T/build-a29b7b89691c); sums in $K/job1922.sha256"
