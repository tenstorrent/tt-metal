#!/bin/bash
# t1644: one "swim map" a cell and seed, for the look that rule A6 asks ("a cell that swims in the difference
# video does not hold"). Source: the people's pair <cell>-off-on.mp4 (OFF left, ON right, each over its own
# frame-to-frame difference video). The lower panels (the two difference videos) are averaged over a window of
# frames (static background stays black, a background that moves all the time glows), x3 gain, four windows a
# clip, tiled. Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1644/swimmap1644.sh [outdir]
P=/home/smarton/fasth3/private/flash/firstlast-rung-shapes
O=${1:-/home/smarton/fasth3/data/t1644/post/swim}; mkdir -p "$O"; rc=0
for c in fl10-768x1344 fl15-768x1344 fl10-1536x672 fl15-1536x672; do
    case $c in fl10-*) WIN=48; SEL="60 110 160 215";; *) WIN=72; SEL="80 160 240 320";; esac
    case $c in *768x1344) CROP="768:672:0:728"; TILE=2x2;; *) CROP="1280:280:0:336"; TILE=1x4;; esac
    sel=$(for n in $SEL; do printf 'eq(n\\,%s)+' "$n"; done); sel=${sel%+}
    for s in 44 42 43; do
        d=$P/s$s; [ $s = 44 ] && d=$P
        f=$d/$c-off-on.mp4; o=$O/$c-s$s.png
        [ -s "$f" ] || { echo "SWIM $c s$s: no pair $f"; rc=1; continue; }
        ffmpeg -v error -y -threads 4 -i "$f" -vf "crop=$CROP,tmix=frames=$WIN,lutyuv=y='min(val*3,255)',select='$sel',tile=$TILE" \
            -frames:v 1 -update 1 "$o" </dev/null && echo "SWIM $c s$s ok windows of $WIN frames ending at $SEL" || { echo "SWIM $c s$s FAILED"; rc=1; }
    done
done
echo "SWIM1644 DONE rc=$rc"
