#!/bin/bash
# Task 1700, project host side, no device: two more fetch streams beside bg2-1700.sh (the tunnel limits each stream,
# not the host), for the labels bg2-1700.sh reaches last. Same file lists, same rsync line, --partial; bg2-1700.sh then
# finds these files whole and goes on to the unpack and the rows. Exit 0 both labels fetched, 4 a stream gave up.
set -uo pipefail
D=${T1700_ROOT:-/home/smarton/fasth3/data/t1700}
BOX=yyz2-c21u08; Q=/mnt/raid/smarton/fasth3-c21u08/t1700; CS=sc1s-n243-f6-t
say() { echo "$(TZ=America/Toronto date +%H:%M:%S) EST $*"; }
RS=(nice -n 19 rsync -a --partial --timeout=60 --rsync-path="nice -n 19 ionice -c3 rsync"
    -e "ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3")
one() {
    local l=$1 n=0
    mkdir -p "$D/out/$l/pack"
    until "${RS[@]}" --ignore-missing-args --files-from="$D/out/$l/fetch-$CS.list" "$BOX:$Q/out/$l/" "$D/out/$l/" 2> "$D/out/$l/bg2p-rsync.err"; do
        n=$((n + 1))
        [ $n -lt 40 ] || { say "FAILED $l: rsync failed $n times"; return 4; }
        sleep 15
    done
    say "fetched $l after $n retries: $(ls "$D/out/$l/pack" | grep -c 'yuv.zst$') packs here"
}
one fl1700d-lofi-3456 & P1=$!
one fl1700d-lofi-456 & P2=$!
RC=0; wait $P1 || RC=4; wait $P2 || RC=4
say "BG2P_DONE rc=$RC"; exit $RC
