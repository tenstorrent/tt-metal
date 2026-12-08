#!/bin/bash
# retry_when probe of task 1472 after the host's reboot of 21:36 PST 12-07 (read-only): exit 1 with one fixed line while
# rest1472.sh runs; exit 0 once it wrote its end marker, or when its driver is gone without one (a reboot, a kill).
OUT=/home/smarton/fasth3/data/t1472/stage
if [ -s "$OUT/rest1472.end" ]; then echo "task 1472: rest1472 ended: $(head -c 200 "$OUT/rest1472.end")"; exit 0; fi
read -r pid boot < "$OUT/rest1472.pid" 2>/dev/null || { echo "task 1472: rest1472 has no pid file: it never started"; exit 0; }
if [ "$boot" != "$(cat /proc/sys/kernel/random/boot_id)" ] || [ ! -d "/proc/$pid" ]; then
    echo "task 1472: the rest1472 driver is gone without its end marker"; exit 0
fi
echo "task 1472: waiting on rest1472 on blx04 (the swap decode of R, then the face pairs)"; exit 1
