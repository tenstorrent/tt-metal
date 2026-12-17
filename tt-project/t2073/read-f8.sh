#!/bin/bash
# Task 2073, phase f8: the arms' sound as flac (lossless, about half the bytes: the link to the reader host is slow),
# read there (run2073.sh, CPU only), rows back to the private folder. Usage: read-f8.sh
set -u
O=/home/smarton/fasth3/data/t2073/out/f8; S=/home/smarton/fasth3/data/t2073/stage-f8; H=yyz2-c31u02
R=/mnt/raid/smarton/fasth3-t1735/t2073; P=/home/smarton/fasth3/private/t2073-flash-sound
SSH="-o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15"
mkdir -p $S; args=()
for f in $O/f8*-s4?.wav; do
  b=$(basename $f .wav)
  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu ffmpeg -v error -y -i $f -c:a flac $S/$b.flac || exit 2
  args+=("$b=$b.flac")
done
timeout 900 rsync --partial --inplace -e "ssh $SSH" $S/f8*.flac $H:$R/in/ || { echo "COPY FAILED rc=$?"; exit 3; }
echo "COPY DONE $(date +%H:%M:%S)"
ssh $SSH $H "rm -f $R/rows-f8.jsonl; bash $R/run2073.sh rows-f8.jsonl ${args[*]} > $R/read-f8.log 2>&1; wc -l < $R/rows-f8.jsonl"
echo "READ rc=$? $(date +%H:%M:%S)"
timeout 120 scp $SSH $H:$R/rows-f8.jsonl $P/rows-words-f8.jsonl || exit 4
echo "ROWS $(wc -l < $P/rows-words-f8.jsonl)"
