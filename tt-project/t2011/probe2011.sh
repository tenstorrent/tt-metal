#!/bin/bash
# Task 2011: read-only wait probe for the pilot stage. Exit 0 once D and M234 on seed 42 are rendered, the chain has
# ended (any outcome) or its process is gone, or 16:30 PST of 12-16 has passed (the point to re-estimate); else 1.
Q=/home/smarton/fasth3/data/t2011
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8087/t2011-pilot.rc
if [ -e $Q/out/D/s42/done ] && [ -e $Q/out/M234/s42/done ]; then echo "t2011 pilot: D and M234 on seed 42 are rendered"; exit 0; fi
if [ -e $Q/chain-pilot.done ] || [ -e $RC ]; then echo "t2011 pilot: the chain has ended"; exit 0; fi
if ! grep -qa chain2011 /proc/1639413/cmdline 2> /dev/null; then echo "t2011 pilot: the chain's process is gone"; exit 0; fi
if [ "$(date +%s)" -ge "$(TZ=America/Los_Angeles date -d '2026-12-16 16:30' +%s)" ]; then echo "t2011 pilot: 16:30 PST passed"; exit 0; fi
echo "t2011 pilot: waiting on the blx04 broker jobs of the pilot (D and M234 on seed 42)"; exit 1
