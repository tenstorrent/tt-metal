#!/bin/bash
# pairs1369.sh <euler|lcm> [seed...]: playable pairs of arm A (start picture held in the 3 full forwards only) against
# as served, same seed, same noise, from the raw exports rows1369.py made. New files only, under pairs-A/.
#   <block>-s<seed>-served-left-A-right.mp4  the whole frame side by side (2 x 960x548), 24 fps
#   <block>-s<seed>-head-2x-slow.mp4         the head and fur window (BOX 100,330,320,240) at 2x, frames 0..32 at a
#                                            quarter speed, served left, A right, frame number drawn
#   <block>-s<seed>-diff-x4.mp4              |A - served| x 4, grey: where the two arms agree the picture stays dark
#   <block>-s<seed>-opening.png              the start picture's window, then frames 1 4 8 16 24: served on top, A below
# Run through harness/bin/fasth3-cpu.
set -euo pipefail
B=${1:?euler or lcm}; shift
case $B in euler) A=2a; O=2e ;; lcm) A=2l; O=2p ;; *) echo "pairs1369.sh euler|lcm [seed...]" >&2; exit 2 ;; esac
X=${T1369_X:-/home/smarton/fasth3/private/head-dip-rate/hold-A}; P=${T1369_P:-/home/smarton/fasth3/private/head-dip-rate/pairs-A}
[ -z "${T1369_ARMS:-}" ] || { A=${T1369_ARMS%,*}; O=${T1369_ARMS#*,}; }  # a dry run on another task's clips
PIC=/home/smarton/fasth3/data/t1369/frames/ex4-first.png
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params bframes=0:mbtree=0"
FF="ffmpeg -nostdin -v error -y -threads 2"
# a label: text (no colon or comma: they end the filter's option), y place, font size
lab() { echo "drawtext=fontfile=$FONT:text='$1':x=8:y=${2:-8}:fontsize=${3:-17}:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=4"; }
WIN="crop=320:240:100:330,scale=640:480:flags=bicubic"
SEL="eq(n\,1)+eq(n\,4)+eq(n\,8)+eq(n\,16)+eq(n\,24)"
mkdir -p $P
[ $# -gt 0 ] || set -- 42 43 49 44 50
for S in "$@"; do
    o=$X/exports/v1t-ex4s-10-f8-$O-s$S-raw.mp4; a=$X/exports/v1t-ex4s-10-f8-$A-s$S-raw.mp4
    [ -e $o ] && [ -e $a ] || { echo "PAIRS1369 $B seed $S: a raw export is missing, left out"; continue; }
    d=$P/$B-s$S
    [ -e $d-served-left-A-right.mp4 ] || { $FF -i $o -i $a -filter_complex \
        "[0:v]scale=960:548,$(lab "served ($O)  seed $S  $B")[x];[1:v]scale=960:548,$(lab "A ($A) start picture held in the 3 full forwards  seed $S")[y];[x][y]hstack=inputs=2" \
        $ENC -r 24 -f mp4 $d-served-left-A-right.tmp && mv $d-served-left-A-right.tmp $d-served-left-A-right.mp4; }
    [ -e $d-head-2x-slow.mp4 ] || { $FF -i $o -i $a -filter_complex \
        "[0:v]trim=end_frame=33,$WIN,$(lab "served ($O) seed $S frame %{n}"),setpts=4*PTS[x];[1:v]trim=end_frame=33,$WIN,$(lab "A ($A) seed $S frame %{n}"),setpts=4*PTS[y];[x][y]hstack=inputs=2" \
        $ENC -r 24 -f mp4 $d-head-2x-slow.tmp && mv $d-head-2x-slow.tmp $d-head-2x-slow.mp4; }
    [ -e $d-diff-x4.mp4 ] || { $FF -i $o -i $a -filter_complex \
        "[0:v]format=gray[x];[1:v]format=gray[y];[x][y]blend=all_mode=difference,lutyuv=y=val*4,scale=960:548,$(lab "4 x |A - served|  seed $S  $B")" \
        $ENC -r 24 -f mp4 $d-diff-x4.tmp && mv $d-diff-x4.tmp $d-diff-x4.mp4; }
    if [ ! -e $d-opening.png ]; then
        for t in $O $A; do
            $FF -i $PIC -i $X/exports/v1t-ex4s-10-f8-$t-s$S-raw.mp4 -filter_complex \
                "[0:v]scale=1344:768:flags=bicubic,$WIN,$(lab "start picture" 8 26)[p];[1:v]select='$SEL',$WIN,tile=5x1[t];[p][t]hstack=inputs=2,$(lab "$([ $t = $O ] && echo served || echo A) ($t) seed $S $B - start picture then frames 1 4 8 16 24" h-44 26)" \
                -frames:v 1 -vsync 0 -f image2 $d-opening-$t.tmp.png
        done
        $FF -i $d-opening-$O.tmp.png -i $d-opening-$A.tmp.png -filter_complex vstack -frames:v 1 -f image2 $d-opening.tmp.png
        mv $d-opening.tmp.png $d-opening.png; rm -f $d-opening-$O.tmp.png $d-opening-$A.tmp.png
    fi
    echo "PAIRS1369 $B seed $S: $d-served-left-A-right.mp4 $d-head-2x-slow.mp4 $d-diff-x4.mp4 $d-opening.png"
done
