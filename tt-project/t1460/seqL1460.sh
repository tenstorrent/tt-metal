#!/bin/bash
# t1460: one detached sequence for a job of this task: the chain (waits on the blx04 broker by itself), then the CPU-only
# post step, then a marker the wait probe reads.   bash seqL1460.sh <chain name> <label> <plan> [<optional plan>|-] [<max jobs>]
# Markers in tt-project/t1460: seq-<name>.done (one line: chain rc, post rc, PST time). Kills nothing.
D=/home/smarton/fasth3/tt-metal/tt-project/t1460
name=$1
bash "$D/chainL1460.sh" "$@"; crc=$?
prc=-
# SEQ_POST=0: no read step here (the face scene: its windows are written from the start picture first, by hand)
if [ "${SEQ_POST:-1}" = 1 ] && [ -f "$D/postL1460.sh" ]; then
    bash "$D/postL1460.sh" "$name" > "$D/post-$name.log" 2>&1; prc=$?
fi
echo "chain rc=$crc post rc=$prc at $(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$D/seq-$name.done"
exit 0
