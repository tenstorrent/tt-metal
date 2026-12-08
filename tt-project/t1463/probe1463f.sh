#!/bin/bash
# probe1463f.sh: retry_when of task 1463's run 5469 (after the host reboot of 21:36 PST 12-07). Read-only. Exit 0 once
# the post step started in this run has ended, whatever its outcome, or this run's launcher ended with no chain result;
# exit 1 while it waits, with the same line each time. Reads only files written after the reboot (this run's detach
# records and the chain's .done, whose stale copy was moved to c1463c.done.run2 before the launch).
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5469; D=/home/smarton/fasth3/tt-metal/tt-project/t1463
if [ -e $R/after1463f.rc ]; then echo "t1463: post step ended (rc $(cat $R/after1463f.rc))"; exit 0; fi
if [ -e $R/c1463f.rc ] && [ ! -e $D/c1463c.done ]; then echo "t1463: the launcher ended with no chain result"; exit 0; fi
echo "t1463: waits on its one more blx04 job on the head after the fix (swap W1 with no hand step) and the post step"; exit 1
