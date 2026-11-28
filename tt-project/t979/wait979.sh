#!/bin/bash
# t979 wake probe (read-only): exit 0 once the landing job ended and task 990's background sheet is final,
# or from 16:20 PST 11-28 whatever the state (VBench of the other rows is due then); else exit 1.
# Landing job ended = the chain's end marker, or its detached driver's rc file (driver gone), or the broker's own
# row for the chain's last job saying completed or failed (read live).
D=/home/smarton/fasth3/tt-metal/tt-project/t979; S=/home/smarton/fasth3/data/t990/STATUS
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3543/chain979b.rc
a=no; b=no
J=$(awk '$2=="job"{j=$3} END{print j}' $D/chain979b.state 2>/dev/null)
L=$(timeout 20 tt-device-mcp status -j "${J:-205}" 2>/dev/null | awk '/^Status:/{print $2}')
if [ -e $D/chain979b.done ] || [ -e $RC ]; then a=yes; else case "$L" in completed|failed) a=yes ;; esac; fi
grep -q 'all rows scored' $S 2>/dev/null && b=yes
if [ $a = yes ] && [ $b = yes ]; then echo "t979: landing job ended and the background sheet is final"; exit 0; fi
if [ "$(date +%s)" -ge 1795911600 ]; then echo "t979: 16:20 PST passed (landing job ended: $a, job ${J:-205} ${L:-unknown}; background sheet final: $b)"; exit 0; fi
echo "t979 waits: landing job ${J:-205} ${L:-unknown}, ended: $a; background sheet final: $b"; exit 1
