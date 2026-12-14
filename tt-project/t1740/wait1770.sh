#!/bin/bash
# wait1770.sh: the wait probe of task 1770 for the authors' 243-frame render (job lxlong243b on yyz2-c31u02).
# Read-only: one `ttp detach --check --host` (it mirrors the job's rc and log into run dir 7070).
# Exit 0: wake (the render ended, failed or is gone; or it still runs past 21:32 PST 12-13 and ttproject has not been
# sent the new end time yet: marker slip.sent). Exit 1: not yet (the same line each time). ssh failing: exit 1 with the same line (a short tunnel drop must not wake the task), exit 0 past 20:10 PST.
cd /home/smarton/fasth3/tt-metal || exit 2
D=/home/smarton/fasth3/data/t1740/lx243; GATE=1797222000   # 20:20 PST 12-13 (run 7146: the forwards ended 18:47 PST, the decode should end about 19:45 PST)
HGATE=1797221400  # 20:10 PST 12-13: ssh still failing then wakes the task (the final latents are on the project host)
mkdir -p $D
tt-project/harness/bin/ttp detach --check --host yyz2-c31u02 --mirror /home/smarton/fasth3/tt-metal/tt-project/state/runs/7070 \
  /mnt/raid/smarton/fasth3-t1740/detach/lxlong243b.rc > $D/probe.out 2>&1; r=$?
case $r in
  0) echo "wake: the render lxlong243b on yyz2-c31u02 ended with rc 0"; exit 0 ;;
  1) if [ "$(date +%s)" -ge $GATE ] && [ ! -e $D/slip.sent ]; then
       echo "wake: the render lxlong243b still runs past 20:20 PST 12-13 (ttproject and Quad are owed the new end time)"; exit 0
     fi
     echo "waiting: the authors' 243-frame render lxlong243b still runs on yyz2-c31u02"; exit 1 ;;
  255) if [ "$(date +%s)" -ge $HGATE ] && [ ! -e $D/hostdown.seen ]; then
         echo "wake: ssh to yyz2-c31u02 fails past 20:10 PST 12-13 (the run decides: decode the saved latents elsewhere)"; exit 0
       fi
       echo "waiting: the authors' 243-frame render lxlong243b still runs on yyz2-c31u02"; exit 1 ;;
  *) echo "wake: the render's job on yyz2-c31u02 failed or is gone (check exit $r): $(tail -n 2 $D/probe.out | tr '\n' ' ' | cut -c1-200)"; exit 0 ;;
esac
