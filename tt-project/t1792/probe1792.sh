#!/bin/bash
# probe1792.sh   (task 1792): the wake's probe, read-only, local files only.
# Exit 0 when rows of a case are made and not yet read by a model run (rows/<case>.made without rows/<case>.read),
# when the box's render queue failed, or when the watcher (watch1792) ended; else 1 with one fixed line.
D=/home/smarton/fasth3/data/flash-authors-ref/rows
for c in text fl text4 fl4 text4bf16f2 text4bf16; do
  if [ -e $D/$c.made ] && [ ! -e $D/$c.read ]; then echo "rows of $c are made: read them"; exit 0; fi
done
[ ! -e $D/queue2.failed ] || [ -e $D/queue2.read ] || { echo "the second queue (yyz2-d35u02) or its relay failed: $(cat $D/queue2.failed)"; exit 0; }
[ ! -e $D/queue.failed ] || { echo "the box's render queue failed: $(cat $D/queue.failed)"; exit 0; }
RC=${1:-}
if [ -n "$RC" ] && [ -e "$RC" ]; then echo "the watcher ended (rc $(head -c 20 "$RC"))"; exit 0; fi
echo "waits on the authors' CPU renders on yyz2-c21u08 (watch1792)"; exit 1
