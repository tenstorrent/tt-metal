#!/bin/bash
# refgo1200.sh: task #1200's CPU reference under the spec's own start gate (216 GB of host memory available and no
# reference of task 1188 running), from run 4492 on. It first waits, model-free and for at most 90 min, until chain A
# has the like-main clip's banner numbers (or has ended): those CPU steps and the reference share this task's one
# fasth3-cpu place, and the like-main numbers are what the next model run waits for. Then it runs the like-main
# clip's read (read1200.sh, model-free), and only then the reference. Kills nothing.
# usage (detached, resumable): ttp detach ref1200b --resumable --step none -- bash tt-project/t1200/refgo1200.sh
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1200
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4474/chain1200.rc
n=0
until grep -qE "^(like-main: branch|lm: banner numbers failed|lm\\.[0-9]+ .*result none|chain a done)" $D/s3hfc.results 2>/dev/null \
    || [ -e $D/s3hfc.branch ] || [ -e $D/s3hfc.done ] || [ -e $RC ]; do
  n=$((n + 1)); [ $n -le 180 ] || { echo "refgo1200: no like-main numbers in 90 min: starting the reference anyway"; break; }
  sleep 30
done
# The like-main clip's read (crops, sheets, difference video: read1200.sh) goes first: a model run waits for it.
LM=/home/smarton/fasth3/private/sulphur3/hf8-cause/s3hf-ex4s-10-f8-lm-s44.mp4
if [ -s $LM ] && [ ! -e /home/smarton/fasth3/private/sulphur3/hf8-cause/read/lm.done ]; then
  bash $D/read1200.sh lm $LM "ltx-rt 51a4e808fa4c set like main (job 422)" || echo "refgo1200: the like-main read ended rc=$?"
fi
echo "refgo1200: $(TZ=America/Los_Angeles date '+%H:%M PST'): starting the reference's own gates (BLOCK_PAT=/t1188/)"
BLOCK_PAT=/t1188/ WAIT_MEM=1 exec bash $D/refrun1200.sh "$@"
