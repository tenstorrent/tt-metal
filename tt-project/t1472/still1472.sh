#!/bin/bash
# t1472, coordinator's update of 20:15 PST 12-07, step 1: the still-camera read from records. No render, no device job:
# t990 bgstab.py --pairs on clips already on disk (task 1448's hedgehog ex4 first+last and face first+last raw exports),
# S (one pass of 4 Euler) of the same seed as the dense side; and F as the dense side with R as the arm on the hedgehog.
# Rule: RULE-headturn.txt, block "STILL-CAMERA READ FROM RECORDS AND THE ONE PROPOSED JOB" (written first).
# Two fasth3-cpu calls (hedgehog, face) so the task's stage units can take turns. Resumable: a part with its .done is
# skipped. Kills nothing. Exit codes: 3 a clip is missing, 5 bgstab, 6 rows. Marker: $R/still.done.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=tt-project/harness/bin/fasth3-cpu
FV=/home/smarton/fasth3/private/fast-vs-full
R=$FV/headturn/stream-export/still
mkdir -p "$R/log" "$R/viz"
log() { echo "[still $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')] $*"; }
clip() {  # clip <scene: ex4fl|fafl> <token> <seed>: the raw export, wherever task 1448 or task 1422 left it
    local n="srv-$1-10-$2-s$3-raw.mp4" d
    for d in "$FV/headturn/j1/clips" "$FV/clips" "$FV/headturn/face/clips"; do
        [ -s "$d/$n" ] && { echo "$d/$n"; return 0; }
    done
    return 1
}
pairs() {  # pairs <part> <scene> <dense token> <dense name> <arm name:token ...>
    local part=$1 scene=$2 dtok=$3 dname=$4 s a d c; shift 4
    for s in 44 42 43; do
        d=$(clip "$scene" "$dtok" "$s") || { log "no $dname clip of $scene seed $s"; continue; }
        for a in "$@"; do
            c=$(clip "$scene" "${a#*:}" "$s") || { log "no ${a%%:*} clip of $scene seed $s"; continue; }
            echo "$scene:${a%%:*}/$dname-s$s $d $c" >> "$R/pairs-$part.txt"
        done
    done
}
for part in hedgehog face; do
    [ -e "$R/$part.done" ] && { log "$part: done before"; continue; }
    : > "$R/pairs-$part.txt"; rm -f "$R/bgstab-$part.jsonl"
    if [ "$part" = hedgehog ]; then
        pairs $part ex4fl f4-eu S R:f3-eu F:f3r1-2e
        pairs $part ex4fl f3r1-2e F R:f3-eu
        pairs $part ex4fl f4-eu S X:f2r2-2e Y:f1r2-2e A:f3r2-2e B:f4r1-2e L:f3r1-al
    else
        pairs $part fafl f4-eu S R:f3-eu F:f3r1-2e X:f2r2-2e A:f3r2-2e B:f4r1-2e
    fi
    [ -s "$R/pairs-$part.txt" ] || { log "$part: no pair"; exit 3; }
    log "$part: $(wc -l < "$R/pairs-$part.txt") pair(s)"
    "$CPU" "$PY" tt-project/t990/bgstab.py --pairs "$R/pairs-$part.txt" --out "$R/bgstab-$part.jsonl" --viz "$R/viz" \
        >> "$R/log/bgstab-$part.log" 2>&1 </dev/null || { log "FAILED bgstab $part: $(tail -3 "$R/log/bgstab-$part.log")"; exit 5; }
    echo "$(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$R/$part.done"
    log "$part: bgstab done"
    nice -n 19 "$PY" tt-project/t1472/stillrows1472.py "$R" > "$R/log/rows.log" 2>&1 || { log "FAILED rows: $(tail -3 "$R/log/rows.log")"; exit 6; }
done
echo "still done at $(TZ=America/Los_Angeles date '+%F %H:%M %Z')" > "$R/still.done"
log "done: $R/ROWS-still.txt"
