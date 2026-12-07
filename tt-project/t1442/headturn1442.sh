#!/bin/bash
# headturn1442.sh: step (c) of the coordinator's order of 12:52 PST 12-07 for task #1442: arm L (and Lo) on the
# head-turn line of task 1448's rule (/home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt, line H), beside
# S (one pass of 4 as served), F (3 small + 1 refine, the fast stream recipe) and the 49-forward clip, from the same
# noise, seeds 44, 42, 43. No device job: the clips are on disk (the same first+last hedgehog request). Per clip the
# per-frame band c in the eye window (sharp-chili series.py), then dip1448.py; 2x eye crops at frames 48-64 per
# seed for the look that comes before a number is quoted. Every CPU step runs through fasth3-cpu.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1442
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/eros-adapters; R22=/home/smarton/fasth3/private/fast-vs-full
PIC=/home/smarton/chat-run/chili/ex4-first.jpg      # read only
FIRST=/home/smarton/fasth3/data/t1442/frames/ex4-first.png; M5=$T/t1345/measure1345.py
EYES=310,395,140,70
exec 8>&-
mkdir -p "$R"/{headturn,crops,log}
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a "$R/log/headturn.log"; }
series=()
for s in 44 42 43; do
    for p in "S=$R22/clips/srv-ex4fl-10-f4-eu-s$s-raw.mp4" "F=$R22/clips/srv-ex4fl-10-f3r1-2e-s$s-raw.mp4" \
        "50=$R22/clips/v1n-ex4fl-10-f49-eu-s$s-raw.mp4" "L=$R/clips/L-ex4fl-10-f4-eu-s$s-raw.mp4" "Lo=$R/clips/Lo-ex4fl-10-f4-eu-s$s-raw.mp4"; do
        [ -s "${p#*=}" ] && series+=("${p%%=*} s$s=${p#*=}") || log "missing ${p#*=}"
    done
done
o=$R/headturn/series.txt
if [ ! -s "$o" ] || [ "$(grep -c '^  c ' "$o")" -lt ${#series[@]} ]; then
    env FRS=0-242 QUILL="$EYES" "$CPU" "$PY" -I /home/smarton/fasth3/private/sharp-chili/series.py "$PIC" "${series[@]}" \
        > "$o.tmp" 2>> "$R/log/headturn.err" </dev/null && mv "$o.tmp" "$o" || log "FAILED series"
fi
"$PY" -I "$T/t1448/dip1448.py" "$o" > "$R/headturn/dip.txt" 2>> "$R/log/headturn.err" || log "FAILED dip"
for s in 44 42 43; do
    lab=()
    for e in "${series[@]}"; do case "$e" in *" s$s="*) lab+=("${e%% *}=${e#*=}") ;; esac; done
    c=$R/crops/eyes-move-s$s.jpg
    [ -s "$c" ] || env CROP_FRAMES=48,52,56,60,64 BOX="$EYES" ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$FIRST" "$c" "${lab[@]}" \
        >> "$R/log/headturn.err" 2>&1 </dev/null || log "FAILED eye crops s$s"
done
log "headturn done: $(grep -c '^  c ' "$o") series, $(ls "$R"/crops/eyes-move-s*.jpg 2>/dev/null | wc -l) crop sheets"
