#!/bin/bash
# wake1792.sh   (task 1792) the wake's probe from run 7256 on: read-only, under a minute.
# Exit 0 when a flicker chain of a first + last case ended (its tables or its failure are there) and no model run has
# read it (rows/<case>flick.read), or when a render queue or its relay failed. Else exit 1 with one fixed line.
# The 4-step first + last render on yyz2-d35u02 (pid 1432159) is stopped by the coordinator for order 5706: the
# coordinator alone resumes it (update 00:12 PST 12-14); this probe never looks at it and no run sends it a signal.
X=/home/smarton/fasth3/tt-metal/tt-project; RUN=$X/state/runs/7256; D=/home/smarton/fasth3/data/flash-authors-ref/rows
for c in fl4 fl; do
  if [ -e $RUN/${c}flick.rc ] && [ ! -e $D/${c}flick.read ]; then echo "the flicker chain of $c ended (rc $(head -c 8 $RUN/${c}flick.rc)): read its tables"; exit 0; fi
done
[ ! -e $D/queue2.failed ] || [ -e $D/queue2.read ] || { echo "the second queue (yyz2-d35u02) or its relay failed: $(head -c 200 $D/queue2.failed)"; exit 0; }
[ ! -e $D/queue.failed ] || [ -e $D/queue.read ] || { echo "the box's render queue failed: $(head -c 200 $D/queue.failed)"; exit 0; }
echo "task 1792 waits on the first + last references and their flicker chains"; exit 1
