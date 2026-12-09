#!/bin/bash
# wake1603.sh: retry_when of task 1603. Exit 0 once the seeds 42/43 measure job (after1603, run 6055) and the lane
# pair job of the 10 s 768x1344 clip (lanep1603, run 6096) have both ended, whatever their outcome; 1 while not.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs
[ -e $R/6055/after1603.rc ] && [ -e $R/6096/lanep1603.rc ] && { echo "t1603: both jobs ended"; exit 0; }
echo "t1603: waits on after1603 (yyz2-c31u02) or on the lane pair (yyz2-c21u08)"; exit 1
