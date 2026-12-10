#!/bin/bash
# Task 1700, blx04, no device: the second scene's background rows read from the device job's own mp4 exports
# (<root>/out/<label>/<clip>.mp4, on blx04 since the e2 fetch). Why: the frame packs (1.7 GB) could not cross the
# tunnel: bg2-1700.sh and bg2p-1700.sh ended rc 4 at 14:49 EST of 12-10 (rsync 255, 40 tries each; the loopback
# forward to yyz2-c21u08 then refused connections), so rows1700.sh has no frames to make its own exports from.
# Same tool and reading as the first scene (t990/bgstab.py, default reading of an mp4); the first scene's rows were
# read from exports made from the frames on yyz2-c31u02, so one cross-check pair (first scene, arm E, seed 44, the
# job's own exports) goes to <root>/post/bg2local/ beside the recorded row. bgstab.py's header: on blx04 only through
# fasth3-cpu (one process, 4 threads, nice 19). Run again after a stop: a row that is there is skipped.
#   bg2local-1700.sh        exit 0 every row is there; 1 a row failed
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd); D=${T1700_ROOT:-/home/smarton/fasth3/data/t1700}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
TOOL=$ROOT/tt-project/t990/bgstab.py; X=$D/post/bg2local; mkdir -p "$X" || exit 1
say() { echo "$(TZ=America/Toronto date +%H:%M:%S) EST $*"; }
RC=0
one() {  # <out jsonl> <row label> <stock mp4> <arm mp4> <viz dir>
    [ -s "$1" ] && { say "have $1"; return 0; }
    [ -s "$3" ] && [ -s "$4" ] || { say "FAILED $2: a clip is missing ($3 $4)"; RC=1; return 1; }
    mkdir -p "$(dirname "$1")" "$5"; echo "$2 $3 $4" > "$X/$$.pairs"; t=$SECONDS
    if "$CPU" "$PY" -I "$TOOL" --pairs "$X/$$.pairs" --out "$1.tmp" --viz "$5" >> "$X/bgstab.log" 2>&1 < /dev/null && [ -s "$1.tmp" ]; then
        mv "$1.tmp" "$1"; say "ok $1 $((SECONDS - t))s load $(cut -d' ' -f1 /proc/loadavg)"
    else rm -f "$1.tmp"; say "FAILED $2 ($X/bgstab.log)"; RC=1; fi
    rm -f "$X/$$.pairs"
}
o=$D/out
one "$X/xcheck-mos-n243-f6-t-s44.jsonl" mos-n243-f6-t-s44 "$o/fl1700a-stock/fl1700a-stock-mos-n243-f6-t-s44.mp4" \
    "$o/fl1700a-lofi-456/fl1700a-lofi-456-mos-n243-f6-t-s44.mp4" "$X/viz"
for a in fl1700d-lofi-56 fl1700d-lofi-456 fl1700d-lofi-3456; do
    P=$D/post/$a-vs-fl1700d-stock
    for s in 44 42; do
        one "$P/bg/sc1s-n243-fx-t-s$s.jsonl" "sc1s-n243-fx-t-s$s" "$o/fl1700d-stock/fl1700d-stock-sc1s-n243-f6-t-s$s.mp4" \
            "$o/$a/$a-sc1s-n243-f6-t-s$s.mp4" "$P/bgviz"
    done
done
say "BG2LOCAL_DONE rc=$RC"
exit $RC
