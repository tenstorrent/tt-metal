#!/bin/bash
# t1422 ladder watch: waits for chain lad (blx04 broker jobs of the K8, E8, K12 arms) to end, then runs the CPU post
# step (post1422.sh: export, diff video, measures) and the ladder step (ladder1422.sh: pulse, stills, sheets, rows).
#   ttp detach ladwatch1422 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1422/ladwatch1422.sh
# Writes log/post-lad.done when the rows are ready for the look (probe1422.sh then wakes the task).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/fast-vs-full
here=$T/t1422
while [ ! -e "$here/lad.done" ]; do sleep 60; done
bash "$here/post1422.sh" > "$R/log/post-lad.out" 2>&1; rc=$?
bash "$here/ladder1422.sh" > "$R/log/ladder-lad.out" 2>&1; rc2=$?
echo "$(TZ=America/Los_Angeles date '+%F %T %Z') post rc $rc ladder rc $rc2" > "$R/log/post-lad.done"
ttp progress report result --key "post.lad" "ladder clips exported and measured (post rc $rc, ladder rc $rc2): $R/ladder/LADDER.txt" > /dev/null 2>&1
exit 0
