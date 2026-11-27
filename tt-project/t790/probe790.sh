#!/bin/bash
# t790 wait probe (read-only): exit 0 once the chain has ended (its done marker, or its process ended without one); else 1.
S=/home/smarton/fasth3/data/t790/chain
if [ -e $S/main.done ]; then echo "t790: chain ended rc=$(cat $S/main.done)"; exit 0; fi
if [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/3007/chain790.rc ]; then echo "t790: chain process ended without main.done"; exit 0; fi
echo "t790: chain790 waits on the blx04 broker ($(tail -1 $S/main.results 2>/dev/null | cut -c1-80))"; exit 1
