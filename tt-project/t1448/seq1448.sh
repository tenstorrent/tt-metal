#!/bin/bash
# t1448: one detached sequence for a job of this task: the chain (waits on the blx04 broker by itself), then the CPU-only
# post step, then a marker the wait probe reads.   bash seq1448.sh <chain name> <label> <plan> [<optional plan>|-] [<max jobs>]
# Markers in tt-project/t1448: seq-<name>.done (one line: chain rc, post rc, PST time). Kills nothing.
D=/home/smarton/fasth3/tt-metal/tt-project/t1448
name=$1
bash "$D/chain1448.sh" "$@"; crc=$?
prc=-
# SEQ_POST=0: no read step here (the face scene: its windows are written from the start picture first, by hand)
if [ "${SEQ_POST:-1}" = 1 ] && [ -f "$D/post1448.sh" ]; then
    bash "$D/post1448.sh" "$name" > "$D/post-$name.log" 2>&1; prc=$?
fi
echo "chain rc=$crc post rc=$prc at $(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$D/seq-$name.done"
exit 0
