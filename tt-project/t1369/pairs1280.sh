#!/bin/bash
# pairs1280.sh: the side-by-side pairs again at 1280 px wide (2 x 640x366), labelled, 24 fps, for the chat:
# as served on the left, the arm on the right, same seed, same noise, from the raw exports on record.
#   <block>-s<seed>-served-left-A-right.mp4   arm A (hold in the 3 full forwards only), blx04 jobs 069 (euler), 070 (lcm)
#   euler-s<seed>-served-left-H-right.mp4     arm H (hold in every forward), task 1356's clips, seeds 44 and 42
# New files only, under pairs-A/1280/. Run through harness/bin/fasth3-cpu.
set -euo pipefail
R=/home/smarton/fasth3/private/head-dip-rate; P=$R/pairs-A/1280
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params bframes=0:mbtree=0"
FF="ffmpeg -nostdin -v error -y -threads 2"
# a label: no colon or comma in the text (they end the filter's option)
lab() { echo "drawtext=fontfile=$FONT:text='$1':x=6:y=6:fontsize=14:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=3"; }
pair() {  # left clip, right clip, left label, right label, output
    [ -e "$1" ] && [ -e "$2" ] || { echo "PAIRS1280 $5: a raw export is missing, left out"; return 0; }
    [ -e "$5" ] && return 0
    $FF -i "$1" -i "$2" -filter_complex "[0:v]scale=640:366,$(lab "$3")[x];[1:v]scale=640:366,$(lab "$4")[y];[x][y]hstack=inputs=2" \
        $ENC -r 24 -f mp4 "$5.tmp" && mv "$5.tmp" "$5"
    echo "PAIRS1280 $5"
}
mkdir -p $P
for S in 42 43 49 44 50; do
    X=$R/hold-A/exports
    pair $X/v1t-ex4s-10-f8-2p-s$S-raw.mp4 $X/v1t-ex4s-10-f8-2l-s$S-raw.mp4 "as served  LCM  seed $S" \
        "arm A  hold in the 3 full forwards  LCM  seed $S" $P/lcm-s$S-served-left-A-right.mp4
    pair $X/v1t-ex4s-10-f8-2e-s$S-raw.mp4 $X/v1t-ex4s-10-f8-2a-s$S-raw.mp4 "as served  Euler  seed $S" \
        "arm A  hold in the 3 full forwards  Euler  seed $S" $P/euler-s$S-served-left-A-right.mp4
done
for S in 44 42; do
    X=$R/input/clips-2p
    pair $X/v1t-ex4s-10-f8-2e-s$S-raw.mp4 $X/v1t-ex4s-10-f8-2h-s$S-raw.mp4 "as served  Euler  seed $S" \
        "arm H  hold in every forward  Euler  seed $S" $P/euler-s$S-served-left-H-right.mp4
done
