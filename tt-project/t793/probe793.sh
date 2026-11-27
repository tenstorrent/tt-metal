#!/bin/bash
# t793 wait probe (read-only): exit 0 once the 10 s rows are in (stage 1) or the chain has ended; else 1.
#   probe793.sh first   wake once the first unit (10Eros-Max 4 forwards, 10 s, dense and Sol) is done
#   probe793.sh all     wake once the chain has ended
D=/home/smarton/fasth3/tt-metal/tt-project/t793; O=/home/smarton/fasth3/data/t793/out
if [ -e $D/s1.done ]; then echo "t793: chain ended rc=$(cat $D/s1.done)"; exit 0; fi
if [ "${1:-all}" = first ] && [ -e $O/eros4_f243_t2v/sol/done.r3 ]; then echo "t793: 10 s rows done"; exit 0; fi
if [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/3005/chain793.rc ]; then echo "t793: chain process ended without s1.done"; exit 0; fi
echo "t793: chain793 waits on the blx04 broker ($(tail -1 $D/s1.results 2>/dev/null | cut -c1-80))"; exit 1
