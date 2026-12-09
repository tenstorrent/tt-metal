#!/bin/bash
# video1552.sh W H ON.yuv OFF.yuv OUT.mp4
# A 2x2 video of one t1552 clip pair (raw yuv420p, limited range, 24 fps): top row OFF | ON in colour, bottom row
# each one's frame difference (frame t minus frame t-1, x8 about mid grey, of Y, U and V; frame 0's is flat grey).
# Every cell is scaled to at most 960 wide, so the output is at most 1920 wide. One ffmpeg call, 4 threads; on
# the project host run it as `fasth3-cpu video1552.sh ...`.
set -euo pipefail
[ $# -eq 5 ] || { sed -n '2,6p' "$0" >&2; exit 2; }
W=$1 H=$2 ON=$3 OFF=$4 OUT=$5

CELL=$(( (W < 960 ? W : 960) / 2 * 2 ))
AMP="clip((val-128)*8+128\,0\,255)"
# tblend gives the new frame minus the old one plus 128 and drops frame 0; the cloned first frame keeps the count.
DIFF="tpad=start=1:start_mode=clone,tblend=all_mode=grainextract,setpts=PTS-STARTPTS,lutyuv=y=$AMP:u=$AMP:v=$AMP"

cell_label() { :; }  # no labels on an ffmpeg built without drawtext
# grep reads the whole list (no -q): an early exit would fail the pipe under pipefail.
if ffmpeg -hide_banner -filters 2>/dev/null | grep ' drawtext ' >/dev/null; then
    cell_label() { printf ",drawtext=text='%s':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=4" "$1"; }
fi

GRAPH="[0:v]split[on][ond];[1:v]split[off][offd];"
GRAPH+="[off]scale=$CELL:-2$(cell_label 'OFF')[a];"
GRAPH+="[on]scale=$CELL:-2$(cell_label 'ON')[b];"
GRAPH+="[offd]$DIFF,scale=$CELL:-2$(cell_label 'OFF frame t minus t-1 x8')[c];"
GRAPH+="[ond]$DIFF,scale=$CELL:-2$(cell_label 'ON frame t minus t-1 x8')[d];"
GRAPH+="[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]"

exec ffmpeg -hide_banner -loglevel error -nostdin -y -filter_complex_threads 4 \
    -f rawvideo -pix_fmt yuv420p -s "${W}x${H}" -r 24 -i "$ON" \
    -f rawvideo -pix_fmt yuv420p -s "${W}x${H}" -r 24 -i "$OFF" \
    -filter_complex "$GRAPH" -map '[v]' -threads 4 \
    -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p \
    -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv "$OUT"
