#!/bin/bash
# t1422 ladder post step (rule addendum RULE-addendum-ladder.txt), CPU only, idempotent; run it after post1422.sh
# has exported and measured the clips:
#   bash ladder1422.sh
# For the arms S, F, 5, K8 (8 LCM), E8 (8 Euler), K12 (12 LCM) and 50 on seeds 44, 42, 43, where the clip exists:
#   1. the pulse number of /home/smarton/fasth3/private/pulse/TABLE-existing.txt (log/pulse1432.py, the copy of
#      task 1432's script: step on still pixels at each new latent frame) -> ladder/pulse.jsonl, ladder/pulse.txt
#   2. the diff-mean stills (mean of the x8 frame-difference video over frames 24-96, shown x4) with the sign and
#      leaves numbers -> ladder/diffmean-s<seed>.jpg, .txt
#   3. the 2x crop sheets for the look: sign text, fur, eyes near frame 120, the first 8 and the last 8 frames
#   4. the rows and the lines L1-L5 (ladder1422.py) -> ladder/LADDER.txt, ladder/ladder.json
# Every CPU step runs through fasth3-cpu; Python that reads clips runs with -I.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
R=${T1422_R:-/home/smarton/fasth3/private/fast-vs-full}
L=$R/ladder
LOOK=$T/t1422/look1422.py
PULSE=$R/log/pulse1432.py
exec 8>&-    # give an inherited fasth3-cpu lock back: each command below takes it itself
mkdir -p "$L"
log() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') ladder: $*" | tee -a "$R/log/post.log"; }

# arm -> clip name of a seed, pulse model label, forwards
arms="S|srv-ex4fl-10-f4-eu|v1t|4 F|srv-ex4fl-10-f3r1-2e|v1t|4 5|srv-ex4fl-10-f5-eu|v1t|5 K8|srv-ex4fl-10-f8-lc|v1t|8 E8|srv-ex4fl-10-f8-eu|v1t|8 K12|srv-ex4fl-10-f12-lc|v1t|12 50|v1n-ex4fl-10-f49-eu|v1n|49"

: > "$L/pulse.list.tmp"
for seed in 44 42 43; do
    for a in $arms; do
        IFS='|' read -r arm base model fw <<< "$a"
        n=$base-s$seed
        [ -s "$R/clips/$n-raw.mp4" ] && echo "$n|$model $arm|$fw|$R/clips/$n-raw.mp4" >> "$L/pulse.list.tmp"
    done
done
mv "$L/pulse.list.tmp" "$L/pulse.list"
log "pulse on $(wc -l < "$L/pulse.list") clips (rows already in pulse.jsonl are kept)"
$CPU $PY -I "$PULSE" read "$L/pulse.jsonl" "$L/pulse.list" >> "$R/log/ladder-pulse.log" 2>&1 || log "pulse read failed (rc $?)"
$CPU $PY -I "$PULSE" table "$L/pulse.jsonl" > "$L/pulse.txt" 2>> "$R/log/ladder-pulse.log" || log "pulse table failed (rc $?)"

for seed in 44 42 43; do
    diffs=""; raws=""; lad=0
    for a in $arms; do
        IFS='|' read -r arm base model fw <<< "$a"
        n=$base-s$seed
        [ -s "$R/clips/$n-diff.mp4" ] && diffs="$diffs $R/clips/$n-diff.mp4"
        if [ -s "$R/clips/$n-raw.mp4" ]; then
            raws="$raws $R/clips/$n-raw.mp4"
            case $arm in K8|E8|K12) lad=$((lad + 1));; esac
        fi
    done
    [ "$lad" -gt 0 ] || { log "seed $seed: no ladder clip yet"; continue; }
    stamp="$L/sheets-s$seed.$(echo $raws | md5sum | cut -c1-8)"
    [ -e "$stamp" ] && { log "seed $seed: sheets are current"; continue; }
    log "seed $seed: diff-mean still and crop sheets, rows top to bottom: $(for r in $raws; do basename "$r" -raw.mp4; done | tr '\n' ' ')"
    $CPU $PY -I "$LOOK" mean "$L/diffmean-s$seed.jpg" 24 96 $diffs > "$L/diffmean-s$seed.txt" 2>> "$R/log/ladder-look.log" || log "diff-mean s$seed failed (rc $?)"
    # 2x crops of thin structures: the sign text and the fur at 8, 24, 120; one row per arm in the order above
    $CPU $PY -I "$LOOK" frames "$L/sign-s$seed.jpg" 8,24,120,200 1150,300,192,192 2 $raws 2>> "$R/log/ladder-look.log" || log "sign sheet s$seed failed"
    $CPU $PY -I "$LOOK" frames "$L/fur-s$seed.jpg" 8,24,120 100,330,320,240 2 $raws 2>> "$R/log/ladder-look.log" || log "fur sheet s$seed failed"
    # L4: eyes near frame 120 (blink, colour fringe), the first 8 frames (head dip, start flash), the last 8 (end)
    $CPU $PY -I "$LOOK" frames "$L/eyes-s$seed.jpg" 116,118,120,122,124,126,128 282,350,160,140 2 $raws 2>> "$R/log/ladder-look.log" || log "eyes sheet s$seed failed"
    $CPU $PY -I "$LOOK" frames "$L/head-s$seed.jpg" 0,1,2,4,6,8 200,250,400,330 1 $raws 2>> "$R/log/ladder-look.log" || log "head sheet s$seed failed"
    $CPU $PY -I "$LOOK" frames "$L/last-s$seed.jpg" 235,237,239,240,241,242 200,250,400,330 1 $raws 2>> "$R/log/ladder-look.log" || log "last sheet s$seed failed"
    $CPU $PY -I "$LOOK" chroma - 282,350,160,140 $raws > "$L/chroma-s$seed.txt" 2>> "$R/log/ladder-look.log" || log "chroma s$seed failed"
    rm -f "$L"/sheets-s$seed.*; : > "$stamp"
done

$CPU $PY -I "$T/t1422/ladder1422.py" > "$R/log/ladder-table.out" 2>&1 || log "ladder1422.py failed (rc $?): $(tail -n 3 "$R/log/ladder-table.out" | tr '\n' ' ')"
log "done: $L/LADDER.txt ($(grep -c . "$L/LADDER.txt" 2>/dev/null) lines)"
