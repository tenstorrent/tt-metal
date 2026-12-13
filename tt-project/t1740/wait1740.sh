#!/bin/bash
# wait1740.sh <local detached job path>: the wait probe of task 1740. Reads the box first (the render's own job
# state on yyz2-c31u02 through `ttp detach --check --host`), then the local fetch-and-read driver post1740.sh.
# Exit 0: wake (render failed or gone; or render done and the driver ended; or render done 25 minutes ago and the
# driver still has no end marker). Exit 1: not yet (the same line each time). Exit 255: ssh to the box fails.
cd /home/smarton/fasth3/tt-metal || exit 2
D=/home/smarton/fasth3/data/t1740/lx107; J=$1
tt-project/harness/bin/ttp detach --check --host yyz2-c31u02 --mirror /home/smarton/fasth3/tt-metal/tt-project/state/runs/6918 \
  /mnt/raid/smarton/fasth3-t1740/detach/lx1740 > $D/probe.out 2>&1; r=$?
case $r in
  1) echo "waiting: the LightX2V reference still renders on yyz2-c31u02"; exit 1 ;;
  255) echo "waiting: ssh to yyz2-c31u02 does not answer"; exit 255 ;;
  0) ;;
  *) echo "wake: the render's job on yyz2-c31u02 failed or is gone (check exit $r): $(tail -n 2 $D/probe.out | tr '\n' ' ' | cut -c1-200)"; exit 0 ;;
esac
[ -e $D/POST.rc ] && { echo "wake: render done; fetch and read ended with $(cat $D/POST.rc)"; exit 0; }
[ -e $D/SEEN ] || date +%s > $D/SEEN
[ $(($(date +%s) - $(cat $D/SEEN))) -gt 1500 ] && { echo "wake: render done; fetch and read ($J) have no end marker after 25 minutes"; exit 0; }
echo "waiting: render done on yyz2-c31u02, fetch and read still run"; exit 1
