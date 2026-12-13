#!/bin/bash
# t1739: TT Console LightX2V text clips of the `mo` prompt at seeds 45, 46, 47, made the way task 1745 made seeds 42-44
# (console1739.py: t1745/console1745.py with the seed list widened; the key is read inside it, never printed, logged,
# copied or moved), then the one encode of t1745/enc1745.sh (x264 veryfast crf 17, yuv420p, 4 threads, through fasth3-cpu).
# No device job. Writes /home/smarton/fasth3/data/t1739/console/{clips,enc,log}, then DONE or FAILED there.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1739/console; CPU=$P/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p $D/enc $D/log; rm -f $D/FAILED
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') cons1739: $*" | tee -a $D/log/cons.log; }
bad=0
for s in 45 46 47; do
  c=ttc-lx-mos-t-s$s
  if ! [ -e $D/clips/$c ]; then
    $PY -I $P/t1739/console1739.py $D mos-t-s$s >> $D/log/console-$s.log 2>&1; say "$c request rc=$?: $(tail -n 2 $D/log/console-$s.log | head -n 1 | cut -c1-160)"
  fi
  [ -s $D/clips/$c/$c.mp4 ] || { say "$c: no clip"; bad=1; continue; }
  if ! [ -s $D/enc/$c.mp4 ]; then
    $CPU ffmpeg -nostdin -loglevel error -y -i $D/clips/$c/$c.mp4 -map 0:v -map 0:a? -c:a copy -c:v libx264 -preset veryfast -crf 17 \
      -pix_fmt yuv420p -threads 4 $D/enc/$c.tmp.mp4 2>> $D/log/enc.err < /dev/null && mv $D/enc/$c.tmp.mp4 $D/enc/$c.mp4
  fi
  if [ -s $D/enc/$c.mp4 ]; then say "$c encoded, sha256 $(sha256sum $D/enc/$c.mp4 | cut -c1-16)"; else say "$c: encode failed"; bad=1; fi
done
if [ $bad = 0 ]; then touch $D/DONE; else touch $D/FAILED; fi
say "end, bad=$bad"
exit $bad
