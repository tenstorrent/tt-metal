#!/bin/bash
# Proof job of the wrapper fix (task 1486, tt-buddy note 1117a7ba1ad70f6c): reads only, opens no chip, writes nothing
# but its own log. Run as: start1467.sh ... own TAG 150 t1486/proof1486.sh
echo "proof1486 $(date '+%T %Z'): host $(hostname -s), up since $(uptime -s), load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "proof1486: chips listed $(ls /dev/tenstorrent | wc -l), cgroup $(sed -n 's/^0:://p' /proc/self/cgroup)"
echo "proof1486: pids in the job's scope now: $(tr '\n' ' ' < /sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)/cgroup.procs 2> /dev/null)"
exit 0
