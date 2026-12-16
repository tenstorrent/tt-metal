#!/bin/bash
# Task 1952: stage the kit and the inputs on yyz2-c21u08 under /mnt/raid/smarton/fasth3-c21u08/t1952 (this task's own
# folder). Task 1946's inputs are linked (v1t, no space) or copied on the box; the woman set comes from blx04. No device.
# stage1952.sh <arms joined by +>: ends with the job script's check mode (0 nothing missing).
set -u
HERE=$(cd "$(dirname "$0")" && pwd); BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1952
ARMS=${1:?arms}; SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"; W=/home/smarton/fasth3/private/voice-ref/set-woman
free=$($SSH $BOX "df -BG --output=avail /mnt/raid | tail -n 1 | tr -dc 0-9") || exit 1
[ "$free" -ge 152 ] || { echo "stage1952: $free G free on /mnt/raid, under 152: nothing staged"; exit 75; }
$SSH $BOX "set -e; mkdir -p $Q/bin $Q/env $Q/job $Q/in/scene $Q/cwd $Q/rc $Q/jobs $Q/out $Q/home $Q/tmp
 [ -e $Q/in/v1t.safetensors ] || ln $T/t1946/in/v1t.safetensors $Q/in/v1t.safetensors
 cp -p $T/t1946/in/voiceB-ref.wav $T/t1946/in/home.png $T/t1946/in/prompt.txt $Q/in/
 sed 's#/t1946/#/t1952/#g' $T/t1946/env/c21.env > $Q/env/c21.env; cp $T/t1946/job.env $Q/job.env" || exit 1
for f in first.jpg last.jpg prompt.txt; do scp -q -o BatchMode=yes $W/$f $BOX:$Q/in/scene/$f.new || exit 1; done
scp -q -o BatchMode=yes $HERE/job1952c.sh $BOX:$Q/bin/job1952c.sh.new || exit 1
scp -q -o BatchMode=yes $HERE/drive1952.py $BOX:$Q/job/drive1952c.py.new || exit 1
$SSH $BOX "set -e; for f in $Q/in/scene/first.jpg $Q/in/scene/last.jpg $Q/in/scene/prompt.txt $Q/bin/job1952c.sh $Q/job/drive1952c.py; do mv \$f.new \$f; done
 cd $Q/in; sha256sum voiceB-ref.wav home.png prompt.txt scene/first.jpg scene/last.jpg scene/prompt.txt | cut -c1-16,65-
 grep -c . $Q/env/c21.env; grep TRANSFORMER_FILE $Q/env/c21.env; df -BG --output=avail /mnt/raid | tail -n 1
 bash $Q/bin/job1952c.sh r2 check $ARMS"
