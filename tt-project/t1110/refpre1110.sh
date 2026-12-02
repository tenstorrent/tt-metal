#!/bin/bash
# t1110: only forward 1 of the Mystic fp32 reference at a cell where the device shows Mystic repainting and plain Turbo
# keeping (10s-896x512, seed 42: 8 forwards would take about 28 h), with its preview clip, strip and bgkept line. Waits
# for the job before it to end (its .rc file: one fasth3-cpu process a task), then runs refrun1110.sh with T1110_LAST=1.
#   refpre1110.sh <cell> <the earlier job's .rc file>
set -u
c=${1:?cell}; rcf=${2:?rc file}
until [ -e $rcf ]; do sleep 120; done
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') the job before ended rc=$(cat $rcf | tr '\n' ' '); forward 1 of the Mystic reference of $c starts"
T1110_LAST=1 exec bash /home/smarton/fasth3/tt-metal/tt-project/t1110/refrun1110.sh $c
