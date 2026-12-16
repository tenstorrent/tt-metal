#!/bin/bash
# Task 2011: read-only wait probe for the pilot stage. Exit 0 once the pilot stage is done (all four cells on seed 42),
# a job has stopped on a render that is not its arm's clip (out/failed), the chain has ended (any outcome) or its
# process is gone, or 17:30 PST of 12-16 has passed (the point to re-estimate); else 1.
Q=/home/smarton/fasth3/data/t2011
PIDF=$Q/chain-pilot.pid
if [ -e $Q/out/done-pilot ]; then echo "t2011 pilot: the stage is done"; exit 0; fi
if [ -e $Q/out/failed ]; then echo "t2011 pilot: a job stopped on a render that was not accepted"; exit 0; fi
if [ -e $Q/chain-pilot.done ]; then echo "t2011 pilot: the chain has ended"; exit 0; fi
if ! grep -qa chain2011 /proc/$(cat $PIDF 2> /dev/null || echo 0)/cmdline 2> /dev/null; then echo "t2011 pilot: the chain's process is gone"; exit 0; fi
if [ "$(date +%s)" -ge "$(TZ=America/Los_Angeles date -d '2026-12-16 17:30' +%s)" ]; then echo "t2011 pilot: 17:30 PST passed"; exit 0; fi
echo "t2011 pilot: waiting on the blx04 broker jobs of the pilot (D, M234, N and NE on seed 42)"; exit 1
