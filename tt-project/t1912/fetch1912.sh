#!/bin/bash
# fetch1912.sh: copies task 1912's records, logs and clips (as the job wrote them, untouched) from yyz2-d30u08
# to blx04. Clips go flat into the Momo folder, records under records/. Plain rsync reads over ssh through
# `ttp copy`, one at a time (the route is slow: about 100-250 KiB/s). Safe to run again: rsync skips what is whole.
D=/home/smarton/fasth3/private/flash-sol/momo; K=/mnt/raid/smarton/fasth3-d30u08/t1912; L=t1912momo-served
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
E="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15"
mkdir -p $D/records/$L $D/records/jobs || exit 1
timeout 300 $TTP copy -- rsync -a -e "$E" --exclude frames --exclude '*.npy' --exclude noise --exclude '*.mp4' yyz2-d30u08:$K/out/$L/ $D/records/$L/ || echo "small pass rc $?"
timeout 300 $TTP copy -- rsync -a -e "$E" --exclude '*.yuv' yyz2-d30u08:$K/jobs/ $D/records/jobs/ || echo "jobs pass rc $?"
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cd $K/out/$L && sha256sum *.mp4 noise/* 2> /dev/null; ls -la noise *.mp4 2> /dev/null" > $D/records/box-sha256.tmp 2> /dev/null && mv $D/records/box-sha256.tmp $D/records/box-sha256.txt
# the seed-42 clips first (the four the page needs), then the rest
timeout 1200 $TTP copy -- rsync -a --partial -e "$E" --include "$L-momos-*-s42-*.mp4" --exclude '*' yyz2-d30u08:$K/out/$L/ $D/ || echo "seed-42 clips pass rc $?"
echo "seed-42 clips here $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $(ls $D/*.mp4 2> /dev/null | wc -l)"
timeout 1500 $TTP copy -- rsync -a --partial -e "$E" --include '*.mp4' --exclude '*' yyz2-d30u08:$K/out/$L/ $D/ || echo "clips pass rc $?"
( cd $D && sha256sum *.mp4 ) > $D/records/here-sha256.txt
echo "fetch ended $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $(ls $D/*.mp4 2> /dev/null | wc -l) clips here"
