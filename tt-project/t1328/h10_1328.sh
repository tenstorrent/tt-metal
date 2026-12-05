#!/bin/bash
# Task 1328 step B: the five-row gate of rule line D7 on task 1324's kept 10-seed clips. CPU only, no render.
# CPU steps go through fasth3-cpu, VBench through fasth3-score --list. A rerun resumes: finished files are skipped.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1328
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/stream-2pass; H=/home/smarton/fasth3/data/t1328/h10
X=/home/smarton/fasth3/private/head-dip-rate/clips; C=/home/smarton/chat-run   # both read only
BOXF=100,330,320,240; SEEDS="42 43 44 45 46 47 48 49 50 51"
ENC="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
export TZ=America/Los_Angeles
grep -q '^D7 ' "$R/RULE-SHARP2P.txt" || { echo "h10: no rule line D7, the rule comes first"; exit 1; }
mkdir -p "$H" "$R/log" "$R/tools" "$R/bg" "$R/vb10"
say() { echo "h10 $(date '+%H:%M:%S PST'): $*"; }
fail() { say "FAILED: $*"; date > "$R/log/failed.h10"; exit 1; }
rm -f "$R/log/failed.h10"
src() { case $1 in S) echo "$X/srv-ex4fl-10-f4-eu-s$2.mp4";; E) echo "$X/srv-ex4fl-10-f3r1-2e-s$2.mp4";; esac; }

say "exports (S = as served, E = 3 small + 1 full Euler)"
for s in $SEEDS; do for a in S E; do
    in=$(src $a $s); [ -s "$in" ] || fail "no clip $in"
    if [ ! -s "$H/$a-s$s.raw.mp4" ]; then
        "$CPU" ffmpeg -v error -y -i "$in" -map 0:v:0 -an -c:v copy -movflags +faststart "$H/.$a-s$s.raw.tmp.mp4" < /dev/null \
            && mv "$H/.$a-s$s.raw.tmp.mp4" "$H/$a-s$s.raw.mp4" || fail "copy $a $s"
    fi
    if [ ! -s "$H/$a-s$s.sharp.mp4" ]; then
        "$CPU" ffmpeg -v error -y -threads 4 -i "$in" -map 0:v:0 -vf unsharp=5:5:0.5:5:5:0 -an $ENC -movflags +faststart \
            "$H/.$a-s$s.sharp.tmp.mp4" < /dev/null && mv "$H/.$a-s$s.sharp.tmp.mp4" "$H/$a-s$s.sharp.mp4" || fail "sharpen $a $s"
    fi
done; done

dims=$(awk 'NR==1{print $3}' "$R/vb/list.txt" 2>/dev/null)
echo "$dims" | grep -q -E '^(-|[a-z_,]+)$' || dims=subject_consistency,background_consistency,imaging_quality
: > "$R/vb10/list.txt.tmp"
for s in $SEEDS; do for a in S E; do
    echo "$H/$a-s$s.sharp.mp4 $a-s$s.h10.sharp $dims $R/vb10/$a-s$s.h10.sharp.log" >> "$R/vb10/list.txt.tmp"
done; done
mv "$R/vb10/list.txt.tmp" "$R/vb10/list.txt"
say "VBench list starts beside the CPU rows (dims $dims)"
"$T/harness/bin/fasth3-score" --list "$R/vb10/list.txt" > "$R/log/vb10.log" 2>&1 &
VBPID=$!

pf() {  # pf <tag> <box or -> clip...
    local tag=$1 box=$2; shift 2
    [ -s "$R/tools/perframe.$tag.txt" ] && return 0
    say "perframe $tag"
    if [ "$box" = - ]; then
        env -u BOX MARGIN=16 "$CPU" "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "$@" > "$R/tools/perframe.$tag.txt.tmp" \
            2> "$R/log/perframe.$tag.err" || fail "perframe $tag"
    else
        MARGIN=16 BOX=$box "$CPU" "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "$@" > "$R/tools/perframe.$tag.txt.tmp" \
            2> "$R/log/perframe.$tag.err" || fail "perframe $tag"
    fi
    mv "$R/tools/perframe.$tag.txt.tmp" "$R/tools/perframe.$tag.txt"
}
rawS=(); rawE=(); shS=(); shE=()
for s in $SEEDS; do rawS+=("$H/S-s$s.raw.mp4"); rawE+=("$H/E-s$s.raw.mp4"); shS+=("$H/S-s$s.sharp.mp4"); shE+=("$H/E-s$s.sharp.mp4"); done
pf fur.h10s.S "$BOXF" "${shS[@]}"; pf fur.h10s.E "$BOXF" "${shE[@]}"
pf whole.h10r.S - "${rawS[@]}";    pf whole.h10r.E - "${rawE[@]}"
pf whole.h10s.S - "${shS[@]}";     pf whole.h10s.E - "${shE[@]}"

bgrun() {  # bgrun <raw|sharp>: cut against served, same seed, same export
    local mode=$1 cell=h10.$1
    [ -e "$R/log/done.bg.$cell" ] && return 0
    say "background $cell"
    : > "$R/bg/pairs-$cell.txt.tmp"
    for s in $SEEDS; do echo "H31e-s$s.$mode $H/S-s$s.$mode.mp4 $H/E-s$s.$mode.mp4" >> "$R/bg/pairs-$cell.txt.tmp"; done
    mv "$R/bg/pairs-$cell.txt.tmp" "$R/bg/pairs-$cell.txt"
    "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$R/bg/pairs-$cell.txt" --out "$R/bg/rows-$cell.jsonl" --viz "$R/bg/viz-h10" \
        --cell "$cell" > "$R/log/bgstab-$cell.log" 2>&1 || fail "bgstab $cell"
    date > "$R/log/done.bg.$cell"
}
bgrun raw; bgrun sharp

say "waits for the VBench list"
wait $VBPID; say "VBench list ended rc $?"
n=$(cat "$R"/vb10/*.log 2>/dev/null | grep -c '^VB ')
if [ -s "$D/h10table1328.py" ]; then
    "$CPU" "$PY" -I "$D/h10table1328.py" "$R" > "$R/log/h10table.log" 2>&1 || fail "table (see $R/log/h10table.log)"
fi
[ "$n" -ge 20 ] || fail "VBench: $n of 20 rows (see $R/log/vb10.log)"
date > "$R/log/done.h10"; say "all done"
