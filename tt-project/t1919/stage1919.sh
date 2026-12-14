#!/bin/bash
# Task 1919: stages its job kit on yyz2-d30u08 (CPU only, no device) in task 1918's folder there (machine ledger
# #10658): the driver and job script of this task, the other speaker's voice (the first 6 s of task 1749's
# voiceB-ref.wav, cut on the box with task 1918's cut6.py) and the sums list the job checks before it opens anything.
# Task 1918's files there (its driver, job script, sums list, inputs, clips) are not changed. May be run again.
set -eu
R=/home/smarton/fasth3/tt-metal
K=$R/tt-project/t1919
K8=$R/tt-project/t1918
BX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1918
V=/mnt/raid/smarton/fasth3-t1793/in/voice
VB=$T/t1749/in/voiceB-ref.wav
VB_SHA=9cf79fff52dd11ff # task 1749's voiceB-ref.wav as it was on the box at 22:40 UTC 12-14 (first 16 of its sha256)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
RS=(ttp copy -- rsync -a -c --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
s() { sha256sum < "$1" | cut -c1-64; }
ttp occupancy $BX --step test > /dev/null || { echo "stage1919: occupancy says stay off $BX"; exit 75; }
"${RS[@]}" $K/drive1919.py $K/box/job1919.sh $BX:$Q/bin/
"${SSH[@]}" $BX "cd $Q/in && { [ -s other6.wav ] || { nice -n 19 $T/venv/bin/python -I $Q/bin/cut6.py $VB other6.wav.new 6 && mv other6.wav.new other6.wav; }; } && sha256sum $VB $Q/in/other6.wav $Q/in/voice6.wav $Q/in/ex1-first.png $Q/in/ex1-prompt.txt $V/voice.wav" > $K/box.sha256.new
mv $K/box.sha256.new $K/box.sha256
cat $K/box.sha256
grep -q "^$VB_SHA[0-9a-f]*  $VB\$" $K/box.sha256 || { echo "stage1919: voiceB-ref.wav is not the file on record"; exit 3; }
for f in $Q/in/voice6.wav $Q/in/ex1-first.png $Q/in/ex1-prompt.txt $V/voice.wav; do # the files task 1918's job read
  [ "$(grep "  $f\$" $K/box.sha256 | cut -c1-64)" = "$(grep "  $f\$" $K8/job1918.sha256 | cut -c1-64)" ] || { echo "stage1919: $f differs from task 1918's sums list"; exit 3; }
done
{
  echo "$(s $K/drive1919.py)  $Q/bin/drive1919.py"
  echo "$(s $K/box/job1919.sh)  $Q/bin/job1919.sh"
  grep -E '^[0-9a-f]{64}  /' $K/box.sha256 | grep -v "  $VB\$"
} > $K/job1919.sha256
"${RS[@]}" $K/job1919.sha256 $BX:$Q/
"${SSH[@]}" $BX "sha256sum -c --quiet $Q/job1919.sha256 && echo SUMS-OK-ON-THE-BOX && cat $Q/job.env && ls $Q/bin $Q/in | tr '\n' ' '"
echo
echo "STAGED: $Q (tree $T/tree-c1386094baad, build $T/build-a29b7b89691c); sums in $K/job1919.sha256"
