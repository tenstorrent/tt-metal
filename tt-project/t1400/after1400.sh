#!/bin/bash
# after1400.sh <scene: s1|s2> <chain name> <submit epoch>   (task 1400)
# The model-free tail of one scene. Waits for the scene's chain to end (the s1 call posts the WAIT20 note once, when
# 20 minutes after the submit no job of this task has started), runs the CPU post step (post1400.sh), posts the
# machine rows as the note `ROWS motion2-early <scene>`, then sends the scene's clips to VBench dynamic_degree as
# one list an arm (3 clips each, one Slurm job of at most 30 minutes a list) through fasth3-score --exabox --list,
# waits for both and rebuilds the rows. Markers in the result folder: post-<scene>.done (the rows without VBench
# are on disk) and vb-<scene>.done (both lists ended; their exit codes inside). Safe to run again.
set -u
S=${1:?scene}; C=${2:?chain}; T0=${3:?submit epoch}
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project
D=/home/smarton/fasth3/data/t1400
R=/home/smarton/fasth3/private/blur-textonly/motion2
PY=$ROOT/python_env/bin/python
cd "$ROOT" || exit 2
case $S in s1) CASE=ex6 ;; s2) CASE=ex5w ;; *) exit 2 ;; esac
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
log() { echo "[after1400 $S $(now)] $*"; }
mkdir -p "$R/vb" "$R/log"

w20=
while [ ! -e "$T/t1400/$C.done" ]; do
    p=$(cat "$T/t1400/$C.pid" 2>/dev/null)
    if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null && [ ! -e "$T/t1400/$C.done" ]; then log "chain $C (pid $p) is gone with no done file: going on with the clips on disk"; break; fi
    if [ $S = s1 ] && [ -z "$w20" ] && [ $(( $(date +%s) - T0 )) -ge 1200 ]; then
        w20=1
        if [ -z "$(ls "$D/out/s1" "$D/out/s2" 2>/dev/null)" ]; then
            q=$(tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0; q = 1; next } /^RECENT/ { q = 0 } r && $1 ~ /^[0-9]+$/ { s = s " running " $1 " for " $4 ";" } q && $2 ~ /^[0-9]+$/ { s = s " " $1 ". " $2 }  END { print s }')
            ttp note "WAIT20: task #1400: blx04 jobs $(awk '$2 == "job" { print $3 }' "$T/t1400/m2s1.state" "$T/t1400/m2s2.state" 2>/dev/null | tr '\n' ' ')(scene 1 ex6, scene 2 ex5w; submitted 01:39 PST) have waited 20 minutes for a turn and none has started ($(now)). The broker's line:$q" || true
        fi
    fi
    sleep 20
done
log "chain $C ended: $(tail -n 1 "$T/t1400/$C.results" 2>/dev/null | cut -c1-200)"

bash "$T/t1400/post1400.sh" $S >> "$R/log/post-$S.log" 2>&1
log "post step ended: $(tail -n 1 "$R/log/post-$S.log" | cut -c1-200)"
touch "$R/post-$S.done"
if [ ! -e "$R/early-$S.posted" ]; then
    b=$("$PY" -I -B "$T/t1400/measure1400.py" brief $S 2>> "$R/log/table.err") && [ -n "$b" ] && ttp note "$b" && touch "$R/early-$S.posted"
fi

# VBench dynamic_degree: one list an arm, each call one exabox job; the second starts once the first has its job id
pids=()
for a in tree text; do
    L=$R/vb/list-$S-$a.txt; : > "$L.tmp"
    for s in 42 43 44; do
        n=$S-$CASE-10-$a-s$s; c=$R/clips/$n-raw.mp4
        [ -s "$c" ] && echo "$c $n dynamic_degree $R/vb/$n.log" >> "$L.tmp"
    done
    mv "$L.tmp" "$L"
    [ -s "$L" ] || { log "no clips for list $a"; continue; }
    tt-project/harness/bin/fasth3-score --exabox --list "$L" > "$R/vb/score-$S-$a.log" 2>&1 &
    pids+=("$!:$a")
    log "$a: scoring call started (pid $!)"
    for _ in $(seq 48); do grep -q -E 'exabox job=|left for blx04|adopting' "$R/vb/score-$S-$a.log" && break; sleep 5; done
    log "$a: $(grep -m1 -E 'exabox job=|left for blx04|adopting' "$R/vb/score-$S-$a.log" | cut -c1-200)"
done
rcs=
for p in "${pids[@]}"; do
    wait "${p%%:*}"; r=$?
    log "${p##*:}: scoring call ended rc=$r"
    rcs="$rcs ${p##*:}=$r"
done
"$PY" -I -B "$T/t1400/measure1400.py" table $S > "$R/ROWS-$S.txt.tmp" 2>> "$R/log/table.err" && mv "$R/ROWS-$S.txt.tmp" "$R/ROWS-$S.txt"
echo "$(now)$rcs scores $(grep -a -l '^VB ' "$R"/vb/$S-*.log 2>/dev/null | wc -l) of 6" > "$R/vb-$S.done"
log "done:$rcs"
