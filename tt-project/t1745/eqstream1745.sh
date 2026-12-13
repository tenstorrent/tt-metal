#!/bin/bash
# eqstream1745.sh ORDERFILE [guard]: one equal-encode stream (01:48 PST update of task 1745). For each clip name in ORDERFILE:
# encode it (eqenc1745.sh, NAME=<name>; a per-clip lock keeps the two streams apart), then measure it at once (eqmeas1745.sh).
# With "guard": before each clip wait while the 1-minute host load is over 30 (the second stream gives way).
D=/home/smarton/fasth3/tt-metal/tt-project/t1745
while read -r n; do
  [ -z "$n" ] && continue
  if [ "${2:-}" = guard ]; then while [ "$(cut -d. -f1 /proc/loadavg)" -gt 30 ]; do sleep 30; done; fi
  NAME=$n bash $D/eqenc1745.sh
  NAME=$n bash $D/eqmeas1745.sh
done < "$1"
echo "EQSTREAM-END $1 $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
