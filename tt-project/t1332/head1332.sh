#!/usr/bin/env bash
# Task 1332 (NO2P branch): the head row of RULE-DIP.txt (down-shift D over frames 1-8) on task 1315's old Eros raw
# exports, 8 arms x 3 seeds, into head.jsonl of this task's result folder. Resumes: a clip with a row is skipped.
# CPU work through harness/bin/fasth3-cpu (one process at a time, nice 19, CPUs 16-23). No device, no kill.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/blur-olderos
C=/home/smarton/fasth3/private/blur-4step/clips
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export TZ=America/Los_Angeles
mkdir -p "$R/log"
clips=()
for s in 44 42 43; do
    for a in q7a-ex4fl-10-sv q7a-ex4fl-10-p31 q7a-ex4fl-10-p30 q7a-ex4fl-10-p28 q7a-ex4fl-10-e8 q7ah-ex4fl-10-sv q7ah-ex4fl-10-p30 q7ah-ex4fl-10-e8; do
        clips+=("$C/$a-s$s.mp4")
    done
done
echo "head1332 $(date '+%H:%M:%S PST'): ${#clips[@]} clips"
"$T/harness/bin/fasth3-cpu" "$PY" -I "$T/t1332/head1332.py" "$R/head.jsonl" "${clips[@]}" 2>> "$R/log/head.err"
rc=$?
echo "head1332 $(date '+%H:%M:%S PST'): rc $rc rows $(wc -l < "$R/head.jsonl")"
exit $rc
