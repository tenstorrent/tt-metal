#!/bin/sh
# task 1764, on blx04, called under `ttp lock --cpu yyz2-c21u08 --`: stages the two read scripts on the lane and runs
# the hiss read and the fair detail read there on the lane's CPUs (nice 19, 4 threads). Output: stdout (the caller's log).
#   reads1764.sh hedgehog|owl
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-c21u08; L=/mnt/raid/smarton/fasth3-c21u08/t1764; K=tt-project/t1764
SO="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
chmod 755 $K/reads-lane1764.sh
nice -n 19 rsync -a -c --timeout=120 -e "ssh $SO" $K/hiss1764.py $K/detail1764.py $K/reads-lane1764.sh $BOX:$L/ \
  || { echo "reads1764: staging failed"; exit 3; }
ssh -n $SO $BOX "nice -n 19 $L/reads-lane1764.sh ${1:?hedgehog or owl}"
