#!/bin/bash
# t793 wait probe (read-only): exit 0 once the wait is over, else 1.
#   probe793.sh s1    wake once chain793 (s1.plan) has ended
#   probe793.sh all   wake once the follow-on chain793b (s2.plan) has ended too
D=/home/smarton/fasth3/tt-metal/tt-project/t793; S=/home/smarton/fasth3/tt-metal/tt-project/state/runs
if [ -e $D/s2.done ]; then echo "t793: s2 ended rc=$(cat $D/s2.done)"; exit 0; fi
if [ -e $S/3011/chain793b.rc ]; then echo "t793: follow-on ended without s2.done (rc $(cat $S/3011/chain793b.rc))"; exit 0; fi
if [ -e $D/chain793b.pid ] && ! kill -0 "$(cat $D/chain793b.pid)" 2>/dev/null; then echo "t793: follow-on process is gone"; exit 0; fi
if [ "${1:-all}" = s1 ] && { [ -e $D/s1.done ] || [ -e $S/3005/chain793.rc ]; }; then echo "t793: s1 ended rc=$(cat $D/s1.done 2>/dev/null)"; exit 0; fi
echo "t793: waits on the blx04 broker (s1: $(tail -1 $D/s1.results 2>/dev/null | cut -c1-70); s2: $(tail -1 $D/s2.results 2>/dev/null | cut -c1-70))"; exit 1
