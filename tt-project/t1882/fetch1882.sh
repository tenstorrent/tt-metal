#!/bin/bash
# fetch1882.sh: copies task 1882's records, logs and raw clips (as exported, untouched) from yyz2-d30u08 to blx04.
# Plain rsync reads over ssh, one at a time (the route is slow: about 100-250 KiB/s). Small files first, then the
# clips. It repeats until the chain's rc file is there and a last pass has run. Run under `ttp detach`.
D=/home/smarton/fasth3/data/flash-sol/nvidia-schedule; K=/mnt/raid/smarton/fasth3-d30u08/t1882
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7337/chain1882.rc
E="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15"
pass() {
  timeout 300 rsync -a -e "$E" --exclude 'frames' --exclude '*.npy' --exclude 'noise' --exclude '*.mp4' yyz2-d30u08:$K/out/ $D/ || echo "small pass rc $?"
  timeout 300 rsync -a -e "$E" --exclude '*.yuv' yyz2-d30u08:$K/jobs/ $D/jobs/ || echo "jobs pass rc $?"
  timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cd $K/out && sha256sum */*.mp4 */noise/* 2> /dev/null; ls -la */noise 2> /dev/null" > $D/box-sha256.tmp 2> /dev/null && mv $D/box-sha256.tmp $D/box-sha256.txt
  timeout 1500 rsync -a --partial -e "$E" --exclude 'frames' --exclude '*.npy' --exclude 'noise' yyz2-d30u08:$K/out/ $D/ || echo "clips pass rc $?"
  echo "pass ended $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $(ls $D/*/*.mp4 2> /dev/null | wc -l) clips here"
}
n=0
while [ ! -e $RC ] && [ $n -lt 40 ]; do pass; n=$((n + 1)); [ -e $RC ] || sleep 30; done
pass; pass
echo "fetch ended $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
