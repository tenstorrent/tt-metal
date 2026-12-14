#!/bin/bash
# chore 1: confirm FastH3/ stayed gone after a lock probe, then ack
cd /home/smarton/fasth3/tt-metal || exit 1
ttp lock --probe blx04 >/dev/null 2>&1
sleep 5
t=$(TZ=America/Los_Angeles date +%H:%M)
if [ -e FastH3 ]; then echo "FastH3 CAME BACK at $t after ttp lock --probe blx04"; find -xdev FastH3 | head; exit 1; fi
ttp upstream --ack e3543a6107cb6056 "removed FastH3/ at 02:17 PST 12-14 (one file, no symlink, not open); absent at $t PST after 'ttp lock --probe blx04' run from the repo root (ttp 0.2.2294)"
