#!/bin/bash
# t979: first step of the wake run (run by the worker, not by the daemon: it writes no hand-off). If the landing job
# ended clean, write its proof file and the 4 s background rows (once). Safe to run twice; lands nothing.
D=/home/smarton/fasth3/tt-metal/tt-project/t979; SHA=7ffbb15a356e
if [ "$(cat $D/chain979b.done 2>/dev/null)" != 0 ]; then echo "landing chain has not ended clean (marker: $(cat $D/chain979b.done 2>/dev/null || echo none))"; exit 1; fi
if [ -s /home/smarton/fasth3/data/t979/bg/mystic-r2v-4s-4.land.jsonl ]; then echo "land rows already there"; exit 0; fi
cd /home/smarton/fasth3/tt-metal && bash tt-project/t979/bgland979.sh $SHA
