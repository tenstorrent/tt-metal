#!/bin/bash
# t1141: every symlink under the data folder with its target (read-only), for delete check (c).
O=/home/smarton/fasth3/tt-metal/tt-project/t1141/symlinks-all.txt
nice -n 19 taskset -c 16-31 timeout 900 find /home/smarton/fasth3/data -xdev -type l -printf '%p -> %l\n' > "$O.tmp" 2>/dev/null
rc=$?
[ $rc -eq 0 ] && mv "$O.tmp" "$O"
echo "rc=$rc lines=$(wc -l < "$O" 2>/dev/null)"
exit $rc
