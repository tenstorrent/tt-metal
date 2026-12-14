#!/bin/bash
# wake1792.sh   (task 1792) the wake's probe from run 7256 on: read-only, under a minute.
# Exit 0 when a flicker chain of a first + last case ended (its tables or its failure are there) and no model run has
# read it (rows/<case>flick.read), when a render queue or its relay failed, or once at 02:15 PST 12-14 for the
# obligations' 2-hour progress (rows/progress-0215.done marks it done). Else exit 1 with one fixed line.
# Chains (detached from run 7256): fl4 = fl4flickb (deadline about 07:25 PST; the first fl4flick was stopped by its
# pid at 00:28 PST, its rc 143 means nothing), fl = flflick (deadline about 05:44 PST).
# The 4-step first + last render on yyz2-d35u02 (pid 1432159) is stopped by the coordinator for order 5706: the
# coordinator alone resumes it (update 00:12 PST 12-14); this probe never looks at it and no run sends it a signal.
X=/home/smarton/fasth3/tt-metal/tt-project; RUN=$X/state/runs/7256; D=/home/smarton/fasth3/data/flash-authors-ref/rows
for p in fl4:fl4flickb fl:flflick; do
  c=${p%%:*}; n=${p#*:}
  if [ -e $RUN/$n.rc ] && [ ! -e $D/${c}flick.read ]; then echo "the flicker chain of $c ended (rc $(head -c 8 $RUN/$n.rc)): read its tables"; exit 0; fi
done
[ ! -e $D/queue2.failed ] || [ -e $D/queue2.read ] || { echo "the second queue (yyz2-d35u02) or its relay failed: $(head -c 200 $D/queue2.failed)"; exit 0; }
[ ! -e $D/queue.failed ] || [ -e $D/queue.read ] || { echo "the box's render queue failed: $(head -c 200 $D/queue.failed)"; exit 0; }
if [ "$(date +%s)" -ge 1797243300 ] && [ ! -e $D/progress-0215.done ]; then echo "02:15 PST: file the obligations' progress, then touch rows/progress-0215.done"; exit 0; fi
echo "task 1792 waits on the first + last references and their flicker chains"; exit 1
