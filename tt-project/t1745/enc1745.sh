#!/bin/bash
# enc1745.sh <clip name>...: the one encode step of task 1712's rows (x264 veryfast crf 17, yuv420p, 4 threads) on the
# decoded frames of each TT Console clip as delivered (a second generation: said in the table). CPU only, through
# fasth3-cpu; reads /home/smarton/fasth3/data/console-lines/clips/<name>/<name>.mp4, writes .../enc/<name>.mp4.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/console-lines; CPU=$P/harness/bin/fasth3-cpu
E=$D/enc; M=$D/measures; mkdir -p $E $M; cd $P/t1745
for c in "$@"; do
  src=$D/clips/$c/$c.mp4
  [ -s $src ] || { echo "enc1745: no file for $c"; continue; }
  [ -s $E/$c.mp4 ] && continue
  $CPU ffmpeg -nostdin -loglevel error -y -i $src -map 0:v -map 0:a? -c:a copy -c:v libx264 -preset veryfast -crf 17 \
    -pix_fmt yuv420p -threads 4 $E/$c.tmp.mp4 2>> $M/console.err && mv $E/$c.tmp.mp4 $E/$c.mp4 && echo "enc1745: $c"
done
