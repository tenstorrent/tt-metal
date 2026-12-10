#!/bin/bash
# Task 1700, project host side, no device: the second scene's frames from the lane to this host, then the rows of its
# three picture pairs (C, E, F against stock, seeds 44 42) on the borrowed CPU host, as the chain's pic stage makes them.
# Why: the e2 stage's fetch (12:41-12:58 EST of 12-10) lost the route on all four labels, so the 8 frame packs stayed on
# the lane and the pic stage skipped the pairs ('share no seed with frames on this host'). Nothing is rendered here.
# One file list per label, one rsync at a time, --partial, up to 40 tries each: a cut route resumes the same file.
# Run again after a stop: files that are whole are skipped, rows1700.sh skips what is made.
#   bg2-1700.sh            exit 0 the three pairs have their rows; 4 the route failed; other: rows1700.sh's code
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); D=${T1700_ROOT:-/home/smarton/fasth3/data/t1700}
BOX=yyz2-c21u08; Q=/mnt/raid/smarton/fasth3-c21u08/t1700; CS=sc1s-n243-f6-t
BASE=fl1700d-stock; ARMS="fl1700d-lofi-56 fl1700d-lofi-456 fl1700d-lofi-3456"
say() { echo "$(TZ=America/Toronto date +%H:%M:%S) EST $*"; }
RS=(nice -n 19 rsync -a --partial --timeout=60 --rsync-path="nice -n 19 ionice -c3 rsync"
    -e "ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3")
for l in $BASE $ARMS; do
    L=$D/out/$l/fetch-$CS.list
    [ -s "$L" ] || { say "FAILED $l: no file list $L"; exit 3; }
    mkdir -p "$D/out/$l/pack" "$D/out/$l/frames"
    n=0
    until "${RS[@]}" --ignore-missing-args --files-from="$L" "$BOX:$Q/out/$l/" "$D/out/$l/" 2> "$D/out/$l/bg2-rsync.err"; do
        n=$((n + 1))
        [ $n -lt 40 ] || { say "FAILED $l: rsync failed $n times: $(tail -n 1 "$D/out/$l/bg2-rsync.err" | cut -c1-160)"; exit 4; }
        sleep 15
    done
    say "fetched $l after $n retries: $(ls "$D/out/$l/pack" | grep -c 'yuv.zst$') packs here"
done
BOX1700=$BOX bash "$HERE/fetch1700.sh" clips $CS 44,42 $BASE $ARMS > "$D/chain/$BOX/fetchclips-e2b.log" 2>&1
say "fetch1700.sh clips rc=$? ($(grep -ac FAILED "$D/chain/$BOX/fetchclips-e2b.log") FAILED lines in $D/chain/$BOX/fetchclips-e2b.log)"
for l in $BASE $ARMS; do
    for s in 44 42; do
        [ -s "$D/out/$l/frames/$l-$CS-s$s.yuv" ] || { say "FAILED $l seed $s: no frames after the unpack"; exit 4; }
    done
done
RC=0
for a in $ARMS; do
    n=0; rc=4
    while [ $rc = 4 ] && [ $n -lt 5 ]; do
        n=$((n + 1))
        T1700_SEEDS="44 42" bash "$HERE/rows1700.sh" "$a" $BASE $CS >> "$D/chain/$BOX/rows-$a.log" 2>&1 < /dev/null; rc=$?
        [ $rc != 4 ] || sleep 20
    done
    say "rows1700.sh $a $BASE $CS (seeds 44 42) rc=$rc after $n runs ($D/chain/$BOX/rows-$a.log); background rows: $(ls "$D/post/$a-vs-$BASE/bg" 2> /dev/null | grep -c 'jsonl$')"
    [ $rc = 0 ] || RC=$rc
done
say "BG2_DONE rc=$RC"
exit $RC
