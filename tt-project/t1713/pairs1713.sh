#!/bin/bash
# pairs1713.sh: playable pairs of the low-res-first arms (task 1713), CPU only. Run as
#   tt-project/harness/bin/fasth3-cpu tt-project/t1713/pairs1713.sh
# Per arm and seed, from the mp4 each job exported (same export line in both arms):
#   pairs/pair-<arm>-s<seed>.mp4     stock left, arm right, labelled, 1280 px wide, 24 fps
#   pairs/absdiff-<arm>-s<seed>.mp4  |arm - stock| x8, same frame of both
#   pairs/page-<arm>-s<seed>.mp4     the pair over the two frame-to-frame difference videos (x8)
set -u
D=/home/smarton/fasth3/data/t1713
L=${PAIRS1713_OUT:-/home/smarton/fasth3/private/flash-lowres-1212}
mkdir -p "$L/pairs" "$L/tmp/w" "$L/rows"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X8='lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
DIFF="scale=640:-2:flags=area,format=gbrp,tblend=all_mode=difference,$X8"   # 640 px: the page shows each at that width
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
txt="fontfile=$FONT:x=24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"
lab() { case $1 in
    l4) echo "4 forwards at half size, 2 full" ;;
    l3) echo "3 forwards at half size, 3 full" ;;
    l2) echo "2 forwards at half size, 4 full" ;;
    m2) echo "2 forwards at two-thirds size, 4 full" ;;
esac; }
fail=0
fo() { # fo <out> <ffmpeg args with @TMP@>
    local o=$1 tmp a; local -a cmd=(); shift
    [ -s "$o" ] && return 0
    tmp=$L/tmp/w/$(basename "$o"); rm -f "$tmp"
    for a in "$@"; do cmd+=("${a//@TMP@/$tmp}"); done
    "${cmd[@]}" </dev/null && [ -s "$tmp" ] && mv "$tmp" "$o" && { echo "ok $(basename "$o")"; return 0; }
    rm -f "$tmp"; echo "FAILED $(basename "$o")"; fail=1; return 1
}
for arm in l4 l3 l2 m2; do
    for s in 44 42 43; do
        b=$D/out/c21-t1713-$arm/t1713-$arm-ex4s-n243-f6-e-s$s.mp4
        a=$D/out/c21-t1713-$arm/t1713-$arm-ex4s-n243-f6-e-s$s-$arm.mp4
        [ -s "$b" ] && [ -s "$a" ] || { echo "MISSING $arm s$s"; fail=1; continue; }
        k=$arm-s$s
        fo "$L/pairs/pair-$k.mp4" ffmpeg -v error -y -threads 4 -i "$b" -i "$a" -filter_complex \
            "[0:v]drawtext=text='stock (6 full forwards)':$txt[a];[1:v]drawtext=text='$(lab $arm)':$txt[b];[a][b]hstack=inputs=2,scale=1280:-2" $X264 -an @TMP@
        fo "$L/pairs/absdiff-$k.mp4" ffmpeg -v error -y -threads 4 -i "$a" -i "$b" -filter_complex \
            "[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]blend=all_mode=difference,$X8" $X264 -an @TMP@
        fo "$L/tmp/d-stock-$k.mp4" ffmpeg -v error -y -threads 4 -i "$b" -vf "$DIFF" $X264 -an @TMP@
        fo "$L/tmp/d-arm-$k.mp4" ffmpeg -v error -y -threads 4 -i "$a" -vf "$DIFF" $X264 -an @TMP@
        [ -s "$L/pairs/pair-$k.mp4" ] && [ -s "$L/tmp/d-stock-$k.mp4" ] && [ -s "$L/tmp/d-arm-$k.mp4" ] && \
            fo "$L/pairs/page-$k.mp4" ffmpeg -v error -y -threads 4 -i "$L/pairs/pair-$k.mp4" -i "$L/tmp/d-stock-$k.mp4" \
                -i "$L/tmp/d-arm-$k.mp4" -filter_complex "[1:v][2:v]hstack=inputs=2,scale=1280:-2[x];[0:v][x]vstack=inputs=2" $X264 -an @TMP@
    done
    cp -f "$D/arms/$arm/ROWS-$arm.md" "$L/rows/" 2>/dev/null
done
[ $fail = 0 ] && rm -rf "$L/tmp"
cp -f "$D/RANKED.md" "$L/rows/" 2>/dev/null
echo "PAIRS1713_END fail=$fail n=$(ls "$L/pairs" | wc -l)"
exit $fail
