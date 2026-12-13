#!/bin/bash
# fetchenc1740.sh: on the project host. Encodes the swap job's two lossless yuv420 planes on the lane's CPUs with the
# one-encode line (enc-on-box1740.sh, nice 19, under the lane's cpu lock), fetches the two small mp4s and reads line B1.
set -u
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1740/swap; B=$(cat $D/jobs/swap.box)
T=/mnt/raid/smarton/fasth3-${B#yyz2-}/t1740; SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png
mkdir -p $D/enc $D/read
for try in 1 2 3; do
  ttp lock --cpu --timeout 900 $B -- timeout 150 $SSH $B "bash -s" < $R/tt-project/t1740/swap/enc-on-box1740.sh > $D/read/enc-on-box.log 2>&1 && break
  echo "fetchenc1740: try $try rc $?"; tail -2 $D/read/enc-on-box.log; sleep 30
done
for try in 1 2 3; do
  ttp lock --cpu --timeout 900 $B -- timeout 200 rsync -a -e "$SSH" $B:$T/enc/ $D/enc/ && break; echo "fetchenc1740: rsync try $try rc $?"; sleep 30
done
ls $D/enc/*.x264.mp4 > /dev/null || { echo "fetchenc1740: no clips"; exit 6; }
cd $R && tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1740/dark96.py $PIC $D/enc/*.x264.mp4 > $D/read/dark96-x264.txt 2> $D/read/dark96-x264.err
grep -c "bright end" $D/read/dark96-x264.txt
