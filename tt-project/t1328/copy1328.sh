#!/bin/bash
# Task 1328: copy four clip dumps of task 1324's blx04 job 738 (Euler stream pair, seeds 44 and 42) into our own
# data folder before task 1324's post step trims them to frames 0-12. Read only on task 1324's side. The record
# <name>.json is written last by its driver, so a clip is copied only once its record exists; the copy is checked
# against the record's size and crc32. Ends by itself: all four copied (0), task 1324's chain ended without them
# (3), or 3 hours (4).
set -u
SRC=/home/smarton/fasth3/data/t1324/out/srv; DST=/home/smarton/fasth3/data/t1328/eu
END=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4823/chain1324a.rc
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
NAMES="srv-ex4fl-10-f4-eu-s44 srv-ex4fl-10-f4-eu-s42 srv-ex4fl-10-f3r1-2e-s44 srv-ex4fl-10-f3r1-2e-s42"
export TZ=America/Los_Angeles
mkdir -p "$DST"
say() { echo "copy $(date '+%H:%M:%S PST'): $*"; }
one() {
    local n=$1
    [ -e "$SRC/$n.json" ] && [ -e "$SRC/$n.yuv" ] && [ -e "$SRC/$n.aud.npy" ] || return 1
    ionice -c3 nice -n 19 cp "$SRC/$n.yuv" "$DST/.$n.yuv.tmp" || return 1
    cp "$SRC/$n.json" "$DST/.$n.json.tmp" && cp "$SRC/$n.aud.npy" "$DST/.$n.aud.npy.tmp" || return 1
    nice -n 19 "$PY" -I - "$DST/.$n.json.tmp" "$DST/.$n.yuv.tmp" <<'PYEOF' || { say "$n: copy does not match its record"; return 1; }
import json, sys, zlib
rec = json.load(open(sys.argv[1]))
w, h = rec["size"]
crc, size = 0, 0
with open(sys.argv[2], "rb") as f:
    while chunk := f.read(1 << 24):
        crc, size = zlib.crc32(chunk, crc), size + len(chunk)
ok = size == rec["frames"] * w * h * 3 // 2 and f"{crc:08x}" == rec["crc32"]
print("check", rec["name"], size, f"{crc:08x}", rec["crc32"], rec.get("sampler"), "ok" if ok else "BAD")
sys.exit(0 if ok else 1)
PYEOF
    mv "$DST/.$n.yuv.tmp" "$DST/$n.yuv"; mv "$DST/.$n.aud.npy.tmp" "$DST/$n.aud.npy"; mv "$DST/.$n.json.tmp" "$DST/$n.json"
    date > "$DST/$n.ok"; say "$n copied"
}
t0=$(date +%s); last=0
say "waiting for task 1324's job 738 to write: $NAMES"
while :; do
    left=0
    for n in $NAMES; do
        [ -e "$DST/$n.ok" ] && continue
        one "$n" || left=$((left + 1))
    done
    [ "$left" = 0 ] && { say "all four copied"; exit 0; }
    [ "$last" = 1 ] && { say "task 1324's chain a ended, $left clip(s) never seen whole"; exit 3; }
    [ -e "$END" ] && last=1
    [ $(($(date +%s) - t0)) -gt 10800 ] && { say "3 hours, $left clip(s) not seen"; exit 4; }
    [ "$last" = 1 ] || sleep 10
done
