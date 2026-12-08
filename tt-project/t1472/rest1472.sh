#!/bin/bash
# t1472, coordinator's update of 21:42 PST 12-07 (the host rebooted at 21:36 PST and cut stage1472b and still1472): what the
# darkening split and the still-camera read still need, from saved state, one fasth3-cpu process at a time (nice 19, 4 threads):
#  1. stage unit y:R:c0: R's latents 0-6 with latent 0 swapped for the CPU-encoded picture; then the stage rows
#  2. the face pairs bgstab had not read (seeds 42, 43), appended to bgstab-face.jsonl; then ROWS-still.txt
# Resumable: stage1472.py skips a unit whose npz exists; face pairs already in the jsonl are left out. Kills nothing.
# Markers written only by this script (none from before the reboot is read): $OUT/rest1472.pid (pid and boot id) and
# $OUT/rest1472.end (the exit code of each part).
set -u
ROOT=/home/smarton/fasth3/tt-metal
OUT=/home/smarton/fasth3/data/t1472/stage
PYR=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
PY=$ROOT/python_env/bin/python
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/fast-vs-full/headturn/stream-export/still
log() { echo "[rest $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
echo "$$ $(cat /proc/sys/kernel/random/boot_id)" > "$OUT/rest1472.pid"
rm -f "$OUT/rest1472.end"
rc_y=-; rc_face=-; rc_rows=-

cd /tmp || exit 1
log "unit y:R:c0 starts"
"$CPU" "$PYR" -I -B "$ROOT/tt-project/t1472/stage1472.py" "$OUT" y:R:c0 rows </dev/null; rc_y=$?
log "unit y:R:c0 rc=$rc_y"

cd "$ROOT" || exit 1
J=$R/bgstab-face.jsonl
[ -s "$R/bgstab-face-rest.jsonl" ] && { cat "$R/bgstab-face-rest.jsonl" >> "$J"; rm -f "$R/bgstab-face-rest.jsonl"; }
[ -e "$J" ] || : > "$J"
grep '}$' "$J" > "$J.tmp"; mv "$J.tmp" "$J"      # a row the reboot cut in the middle is read again
awk -v J="$J" 'BEGIN { while ((getline l < J) > 0) if (match(l, /"label": "[^"]*"/)) seen[substr(l, RSTART + 10, RLENGTH - 11)] = 1 }
     !($1 in seen)' "$R/pairs-face.txt" > "$R/pairs-face-rest.txt"
n=$(wc -l < "$R/pairs-face-rest.txt")
log "face: $n pair(s) left of $(wc -l < "$R/pairs-face.txt")"
if [ "$n" -gt 0 ]; then
    "$CPU" "$PY" tt-project/t990/bgstab.py --pairs "$R/pairs-face-rest.txt" --out "$R/bgstab-face-rest.jsonl" --viz "$R/viz" \
        >> "$R/log/bgstab-face.log" 2>&1 </dev/null; rc_face=$?
    [ -s "$R/bgstab-face-rest.jsonl" ] && { cat "$R/bgstab-face-rest.jsonl" >> "$J"; rm -f "$R/bgstab-face-rest.jsonl"; }
else
    rc_face=0
fi
log "face: bgstab rc=$rc_face, $(wc -l < "$J") row(s)"
[ "$rc_face" = 0 ] && echo "$(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$R/face.done"
nice -n 19 "$PY" tt-project/t1472/stillrows1472.py "$R" > "$R/log/rows.log" 2>&1; rc_rows=$?
log "rows rc=$rc_rows"
echo "y=$rc_y face=$rc_face rows=$rc_rows at $(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$OUT/rest1472.end"
[ "$rc_y" = 0 ] && [ "$rc_face" = 0 ] && [ "$rc_rows" = 0 ]
