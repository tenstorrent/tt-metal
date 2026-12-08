#!/bin/bash
# retry_when of task 1463, run 5469: a live read of this run's own detached jobs (started 21:43 PST 12-07, after the reboot).
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5469; D=/home/smarton/fasth3/tt-metal/tt-project/t1463
BOOT=891c93ea-f6b0-4285-bf3c-d24ef2c988a2
if [ -e $R/after1463f.rc ]; then echo "t1463: post step ended (rc $(cat $R/after1463f.rc))"; exit 0; fi
if [ -e $R/c1463f.rc ] && [ ! -e $D/c1463c.done ]; then echo "t1463: the launcher ended with no chain result"; exit 0; fi
if [ "$(cat /proc/sys/kernel/random/boot_id)" != "$BOOT" ]; then echo "t1463: blx04 rebooted again, the detached chain and post step are gone"; exit 0; fi
echo "t1463: waits on its one more blx04 job on the head after the fix (swap W1 with no hand step) and the post step"; exit 1
