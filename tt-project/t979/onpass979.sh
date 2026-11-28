#!/bin/bash
# t979: mechanical step at the wake: once the landing job ended clean, write its proof file and the 4 s background rows.
D=/home/smarton/fasth3/tt-metal/tt-project/t979; SHA=7ffbb15a356e
[ "$(cat $D/chain979b.done 2>/dev/null)" = 0 ] || { echo "landing chain not ended clean: nothing to do"; exit 0; }
[ -s /home/smarton/fasth3/data/t979/bg/mystic-r2v-4s-4.land.jsonl ] && { echo "land rows already there"; exit 0; }
cd /home/smarton/fasth3/tt-metal && bash tt-project/t979/bgland979.sh $SHA
