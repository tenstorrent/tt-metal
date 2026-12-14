#!/bin/bash
# t1831: copy arm s7's three raw clips (frames.yuv, yuv420p 1344x768, 243 frames) from yyz2-d30u08 to blx04,
# check each against its sha256 on the box, encode an mp4 of each for viewing (CPU only, through fasth3-cpu)
# and drop the raw copy. No device, no lock: a file copy and an encode.
set -u
R=/home/smarton/fasth3/tt-metal; O=/home/smarton/fasth3/data/ref-8step-arms/out; Q=/mnt/raid/smarton/fasth3-d30u08/t1831/out
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
for s in 42 43 44; do
  d=$O/s7/s$s; m=$O/read/clip-s7-s$s.mp4
  [ -s "$m" ] && { echo "have $m"; continue; }
  rsync -e "$SSH" --partial --inplace yyz2-d30u08:$Q/s7/s$s/frames.yuv $d/frames.yuv || { echo "copy s$s failed"; exit 1; }
  a=$($SSH yyz2-d30u08 "sha256sum $Q/s7/s$s/frames.yuv" | cut -d' ' -f1); b=$(sha256sum $d/frames.yuv | cut -d' ' -f1)
  [ -n "$a" ] && [ "$a" = "$b" ] || { echo "sha s$s differs: $a $b"; exit 1; }
  $R/tt-project/harness/bin/fasth3-cpu ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 \
    -i $d/frames.yuv -c:v libx264 -crf 14 -preset medium -pix_fmt yuv420p -threads 4 $m.tmp.mp4 || { echo "encode s$s failed"; exit 1; }
  mv $m.tmp.mp4 $m; rm -f $d/frames.yuv; echo "clip s$s sha $a -> $m $(stat -c %s $m) bytes"
done
echo "clips1831 done"
