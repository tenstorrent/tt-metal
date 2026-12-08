#!/bin/bash
# probe1463.sh: retry_when of task 1463's last wait. Read-only. Exit 0 once the last job's chain (c1463b, detached
# as c1463c in run 5420) and its post step (after1463c) ended, whatever the outcome; 1 while not (the same line each time).
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5420; D=/home/smarton/fasth3/tt-metal/tt-project/t1463
if [ -e $R/after1463c.rc ]; then echo "t1463: post step ended (rc $(cat $R/after1463c.rc))"; exit 0; fi
if [ -e $R/c1463c.rc ] && [ ! -e $D/c1463b.done ]; then echo "t1463: the launcher ended with no chain result"; exit 0; fi
echo "t1463: waits on its last blx04 job (device test case, swap W2) and the post step"; exit 1
