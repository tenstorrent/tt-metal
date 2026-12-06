#!/usr/bin/env bash
# Task 1388 wait probe (read only, model-free): wait1388.sh <marker file> <detach rc file> <what it waits on>
# exit 0 once the marker file exists, or the detached job is gone without it (the wait would then never end); exit 1
# while the wait goes on, with one fixed line. No kill, no device, no ssh.
T=/home/smarton/fasth3/tt-metal/tt-project
M=${1:?marker}; RC=${2:?rc file}; WHAT=${3:-the blx04 broker jobs}
[ -e "$M" ] && { echo "task 1388: $(basename "$M") is there"; exit 0; }
"$T/harness/bin/ttp" detach --check "$RC" > /dev/null 2>&1
[ $? = 1 ] || { echo "task 1388: the detached job ended without $(basename "$M")"; exit 0; }
echo "task 1388: waits on $WHAT"
exit 1
