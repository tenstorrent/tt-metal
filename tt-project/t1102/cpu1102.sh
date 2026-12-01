#!/bin/bash
# t1102 CPU worker: everything of this task's clips that runs on blx04's CPUs, as ONE process tree under fasth3-cpu
# (4 threads, nice 19, cores 16-23; one process at a time a task):
#   ttp detach cpu1102 -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1102/cpu1102.sh
# Steps, each skipped when its file exists (a rerun resumes):
#   1  the crc-checked lossless copy and the one export of each clip of the job folder (t1094/export1094.py,
#      unchanged: x264 veryfast crf 17 yuv420p, no sharpen, with the clip's sound)
#   2  the measures of /home/smarton/fasth3/private/fine-noise/two-pass-request/RULE.txt (m1102.py)
# Ends with its exit code in cpu1102.done (0: both steps done).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1102; D=$P/t1102
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; S12=${1:-3c029caa2783}
O=$R/out/$S12-v1tm025
CLIPS="d4-fl-c4-s42 d4r-fl-c4-s42 2p-fl-c4-s42 2pr-fl-c4-s42 2p-fl-ca-s6 d4-fl-cx-s42 2p42-1024-fl-c4-s42 2ptri-fl-ca-s6"
L=$D/cpu1102.status; M=$D/cpu1102.done; rm -f $M
mkdir -p $R/exports $R/tmp $R/measures
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') $*" >> $L; }
finish() { say "worker ends: $1 ($2)"; echo $1 > $M; exit $1; }
say "worker starts"
need=0; for c in $CLIPS; do [ -s $R/exports/v1tm025-$c.mp4 ] || need=1; done
if [ $need = 1 ]; then
  say "export starts"
  $PY -I $P/t1094/export1094.py $O $R/exports >> $D/cpu1102.log 2>&1 || finish 24 "export rc $?"
  for c in $CLIPS; do [ -s $R/exports/v1tm025-$c.mp4 ] || finish 24 "no export file of $c"; done
  say "export ended: $(wc -l < $R/exports/index.jsonl) clips"
fi
n=0; until [ -s $D/m1102.py ]; do n=$((n + 1)); [ $n -le 80 ] || finish 26 "no m1102.py after 20 min"; sleep 15; done
say "measures start"
$PY $D/m1102.py >> $D/cpu1102.log 2>&1 || finish 25 "measures rc $?"
say "measures ended"
finish 0 "done"
