#!/bin/bash
# t1110: Turbo's fp32 reference on blx04 after Mystic's (17:05 PST update: exabox dropped for tonight, both allowed nodes
# drained). Waits for the Mystic reference job to end (its .rc file: one fasth3-cpu process a task, so the two never
# take turns), then runs refrun1110.sh for the same cell with T1110_REF_ARM=turbo.
#   refturbo1110.sh <cell> <the Mystic job's .rc file>
set -u
c=${1:?cell}; rcf=${2:?rc file}
until [ -e $rcf ]; do sleep 120; done
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') Mystic reference ended rc=$(cat $rcf | tr '\n' ' '); Turbo reference of $c starts"
T1110_REF_ARM=turbo exec bash /home/smarton/fasth3/tt-metal/tt-project/t1110/refrun1110.sh $c
