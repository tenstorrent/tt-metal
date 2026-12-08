#!/bin/bash
# probe1463.sh: retry_when of task 1463's last wait. Read-only. Exit 0 once the one job on the head after the
# release() fix (chain c1463c, detached as c1463d in run 5425) and its post step (after1463d) ended, whatever the
# outcome; 1 while not (the same line each time).
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5425; D=/home/smarton/fasth3/tt-metal/tt-project/t1463
if [ -e $R/after1463d.rc ]; then echo "t1463: post step ended (rc $(cat $R/after1463d.rc))"; exit 0; fi
if [ -e $R/c1463d.rc ] && [ ! -e $D/c1463c.done ]; then echo "t1463: the launcher ended with no chain result"; exit 0; fi
echo "t1463: waits on its one blx04 job on the head after the fix (device test case, swap W1) and the post step"; exit 1
