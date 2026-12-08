#!/bin/bash
# FastH3 task 1467: wake probe for lane1467.sh (model-free, read only, on blx04). Exit 0 once the driver has ended
# (its lane-state is written, or its process is gone, which also covers a reboot of blx04), else 1.
D=${CHAIN1467_DIR:-/home/smarton/fasth3/data/t1467/chain}
if [ -e $D/lane-state ]; then echo "wait1467b: the lane driver ended"; exit 0; fi
p=$(cat $D/lane.pid 2> /dev/null)
if [ -n "$p" ] && grep -qa lane1467 /proc/$p/cmdline 2> /dev/null; then echo "wait1467b: the lane driver runs (jobs on the Beanfield box's broker)"; exit 1; fi
echo "wait1467b: the lane driver is gone"; exit 0
