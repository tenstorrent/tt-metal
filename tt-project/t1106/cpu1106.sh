#!/bin/bash
# t1106 CPU worker: the export and the measures of the device job's clips, ONE process tree under fasth3-cpu:
#   ttp detach cpu1106 -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1106/cpu1106.sh
# Steps, each skipped when its file exists: the crc-checked lossless copy and the one export of each clip
# (t1094/export1094.py, unchanged: x264 veryfast crf 17 yuv420p, no sharpen, with the sound), then m1106.py.
# Ends with its exit code in cpu1106.done.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1106; D=$P/t1106
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
O=$R/out/rows-v1tm025   # a link to the job's folder: the export names its files by this folder's name
CLIPS="2pl-1024-fl-c4-s42 2pl-1024-fl-ca-s6"
L=$D/cpu1106.status; M=$D/cpu1106.done; rm -f $M
mkdir -p $R/exports $R/tmp $R/measures $R/out; [ -e $O ] || ln -s $R/rows $O
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') $*" >> $L; }
finish() { say "worker ends: $1 ($2)"; echo $1 > $M; exit $1; }
say "worker starts"
need=0; for c in $CLIPS; do [ -s $R/exports/v1tm025-$c.mp4 ] || need=1; done
if [ $need = 1 ]; then
  say "export starts"
  $PY -I $P/t1094/export1094.py $O $R/exports >> $D/cpu1106.log 2>&1 || finish 24 "export rc $?"
  for c in $CLIPS; do [ -s $R/exports/v1tm025-$c.mp4 ] || finish 24 "no export file of $c"; done
  say "export ended: $(wc -l < $R/exports/index.jsonl) clips"
fi
say "measures start"
$PY $D/m1106.py >> $D/cpu1106.log 2>&1 || finish 25 "measures rc $?"
say "measures ended"
finish 0 "done"
