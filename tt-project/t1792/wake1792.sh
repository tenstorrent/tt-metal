#!/bin/bash
# wake1792.sh   (task 1792) the wake's probe from run 7256 on: read-only, under a minute, no signal (one ssh ps from 02:55 PST, see backstop).
# Exit 0 when something waits for a model run, else exit 1 with one fixed line:
#   - the early 4-step first + last rows are made (rows/fl4early.made by early1792.sh) and not read (rows/fl4early.read)
#   - a flicker chain of a first + last case ended (its tables or its failure are there) and is not read
#     (rows/<case>flick.read). Chains, detached from run 7256: fl4 = fl4flickb (deadline about 07:25 PST), fl = flflick
#     (deadline about 05:44 PST); the stale fl4flick.rc means nothing.
#   - a render queue or its relay failed
#   - backstop (update 01:23 PST 12-14; the one of 01:30 PST is withdrawn): from 02:55 PST on, while
#     rows/backstop.done is not there, one read-only `ps -o stat=` over ssh of my own paused render on yyz2-d35u02
#     (pid 1432159; task 1825's pid 1423027 left the process list by 01:28 PST). Still in state T: wake the model
#     run, which checks for a newer update and only then sends kill -CONT by pid. Running or gone: the probe writes
#     rows/backstop.done and looks no more. This probe never signals anything; no script or timer of this task does.
#   - the time in rows/progress.next (an epoch) has come: file the obligations' progress and write a new time there
X=/home/smarton/fasth3/tt-metal/tt-project; RUN=$X/state/runs/7256; D=/home/smarton/fasth3/data/flash-authors-ref/rows
now=$(date +%s)
[ ! -e $D/fl4early.made ] || [ -e $D/fl4early.read ] || { echo "the early 4-step first + last rows are made ($(head -c 40 $D/fl4early.made)): read rows/fl4-early-forwards.txt"; exit 0; }
for p in fl4:fl4flickb fl:flflick; do
  c=${p%%:*}; n=${p#*:}
  if [ -e $RUN/$n.rc ] && [ ! -e $D/${c}flick.read ]; then echo "the flicker chain of $c ended (rc $(head -c 8 $RUN/$n.rc)): read its tables"; exit 0; fi
done
[ ! -e $D/queue2.failed ] || [ -e $D/queue2.read ] || { echo "the second queue (yyz2-d35u02) or its relay failed: $(head -c 200 $D/queue2.failed)"; exit 0; }
[ ! -e $D/queue.failed ] || [ -e $D/queue.read ] || { echo "the box's render queue failed: $(head -c 200 $D/queue.failed)"; exit 0; }
if [ "$now" -ge 1797245700 ] && [ ! -e $D/backstop.done ]; then
  st=$(timeout 20 ssh -n -o BatchMode=yes -o ConnectTimeout=10 yyz2-d35u02 'ps -o stat= -p 1432159; echo "seen"' 2> /dev/null | tr -d ' \n')
  case "$st" in
    T*seen) echo "backstop: my paused render on yyz2-d35u02 (pid 1432159) is still stopped after 02:55 PST"; exit 0 ;;
    *seen) echo "$now pid 1432159: ${st%seen}" > $D/backstop.done ;;
  esac
fi
nx=$(head -c 12 $D/progress.next 2> /dev/null | tr -cd 0-9)
if [ -n "$nx" ] && [ "$now" -ge "$nx" ]; then echo "progress time: file the obligations' progress, then write a new epoch to rows/progress.next"; exit 0; fi
echo "task 1792 waits on the first + last references and their flicker chains"; exit 1
