#!/usr/bin/env bash
# Task 1367 probe (model-free, read only): passes once the 10 raw clips of grid g16 have their dynamic_degree score,
# or the post step ended (log/post.done), or the rescore job is no longer running (ended, failed, or gone after a
# reboot). Prints one fixed line and exits 1 while none of these holds.
T=/home/smarton/fasth3/tt-metal/tt-project
G=/home/smarton/fasth3/private/blur-olderos/grid10b
RC=$T/state/runs/4958/rescore1367.rc
n=$(cat "$G"/vb/q7a-ex4fl-10-g16-s*-raw.dd.log 2> /dev/null | grep -c '^VB ')
if [ "${n:-0}" -ge 10 ]; then echo "task 1367: grid g16's 10 raw clips have their dynamic_degree score"; exit 0; fi
if [ -e "$G/log/post.done" ]; then echo "task 1367: the post step ended"; exit 0; fi
"$T/harness/bin/ttp" detach --check "$RC" > /dev/null 2>&1
if [ $? != 1 ]; then echo "task 1367: the rescore job is not running (ended, failed or gone)"; exit 0; fi
echo "task 1367: waits on the dynamic_degree scores of grid g16's 10 raw clips (fasth3-score lists)"
exit 1
