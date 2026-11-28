#!/bin/bash
# t979: mechanical step once wait979.sh passes: if the landing job ended clean, write its proof file and the 4 s
# background rows (once). Always exits 3: a worker run must judge the rows and push; this script lands nothing.
D=/home/smarton/fasth3/tt-metal/tt-project/t979; SHA=7ffbb15a356e
if [ "$(cat $D/chain979b.done 2>/dev/null)" != 0 ]; then echo "landing chain has not ended clean (marker: $(cat $D/chain979b.done 2>/dev/null || echo none))"
elif [ -s /home/smarton/fasth3/data/t979/bg/mystic-r2v-4s-4.land.jsonl ]; then echo "land rows already there"
else cd /home/smarton/fasth3/tt-metal && bash tt-project/t979/bgland979.sh $SHA; echo "bgland979 rc=$?"; fi
echo "t979 wake: judge row 1 (land-proof-$SHA.txt, the 4 s land rows, 990's final table), then ttp push --detach"
exit 3
