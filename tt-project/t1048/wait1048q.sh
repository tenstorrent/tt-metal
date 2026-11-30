#!/bin/bash
# t1048 wake probe: passes once the QKV confirm chain has ended (chain1048q.done), or after 15:45 PST 11-30 whatever its state.
D=/home/smarton/fasth3/tt-metal/tt-project/t1048
if [ -e $D/chain1048q.done ]; then echo "t1048: QKV confirm chain ended $(cat $D/chain1048q.done)"; exit 0; fi
if [ "$(date +%s)" -ge 1796082300 ]; then echo "t1048: QKV confirm chain still open at the time cap"; exit 0; fi
echo "t1048 waits on the QKV confirm chain (blx04 broker): $(tail -1 $D/chain1048q.results 2>/dev/null | cut -c1-120)"; exit 1
