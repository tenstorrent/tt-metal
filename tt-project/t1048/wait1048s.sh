#!/bin/bash
# t1048 wake probe: passes once the exact-math split chain has ended (chain1048s.done), or after 14:02 PST 11-30 whatever its state.
D=/home/smarton/fasth3/tt-metal/tt-project/t1048
if [ -e $D/chain1048s.done ]; then echo "t1048: split chain ended $(cat $D/chain1048s.done)"; exit 0; fi
if [ "$(date +%s)" -ge 1796076166 ]; then echo "t1048: split chain still open at the time cap"; exit 0; fi
echo "t1048 waits on the exact-math split chain (blx04 broker): $(tail -1 $D/chain1048s.results 2>/dev/null | cut -c1-120)"; exit 1
