#!/bin/bash
# Task 1936: the videos and crops of the sheet, from the k25 exports (what a user gets today) of <clips>.
# Per arm and seed (arm = every <arm>-s<seed>-k25.mp4 but base):
#   <page>/v/<arm>-s<seed>.mp4       2x2: base left, arm right; under each its difference video (frame minus the
#                                    frame before, absolute per colour channel, times 8: task 1923's form)
#   <page>/c/<arm>-s<seed>-teeth.mp4 3x crop (nearest neighbour) of the mouth window, base left, arm right, 49 frames
#                                    around the seed's teeth frame (base row's teeth pick in measures.jsonl)
#   <page>/c/<arm>-s<seed>-knit.mp4  the same of the sweater window, frames 194..242 (the low-motion end pose)
#   <page>/c/<clip>-teeth.png, -knit.png  3x stills at the teeth frame and at frame 230 (seed 43: 220), base too
# One encode for all: libx264 veryfast crf 17 with serving's x264-params, 24 fps. A file that exists is kept.
# Project host, CPU, under fasth3-cpu:  sheet1936.sh <clips folder> <page folder> [<frames, for a test>]
set -u
D=$1; P=$2; N=${3:-0}; mkdir -p "$P/v" "$P/c"
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X='colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0'
L="lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)'"
DF="tblend=all_mode=difference,$L,tpad=start=1:start_mode=clone,setpts=N/(24*TB)"
ENC=(-r 24 -c:v libx264 -preset veryfast -crf 17 -x264-params "$X" -an)
MOUTH=160:80:608:280; KNIT=160:112:416:548     # w:h:x:y of rows1927.py's windows
FF=(ffmpeg -nostdin -loglevel error -y -threads 4)
[ "$N" -gt 0 ] && LIM=(-frames:v "$N") || LIM=()
knit_frame() { [ "$1" = 43 ] && echo 220 || echo 230; }
teeth_frame() { $PY -I -c "
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    if r['arm'] == 'base' and r['seed'] == int(sys.argv[2]): print(r['teeth']['pick']); break
else: print({42: 165, 43: 46, 44: 42}[int(sys.argv[2])])" "$D/measures.jsonl" "$1"; }
pair() {  # <base> <arm> <w:h:x:y> <first frame> <out>: 3x crop pair, 49 frames
  local a=$4; [ "$a" -lt 0 ] && a=0
  local c="trim=start_frame=$a:end_frame=$((a + 49)),setpts=N/(24*TB),crop=$3,scale=iw*3:ih*3:flags=neighbor"
  "${FF[@]}" -i "$1" -i "$2" -filter_complex "[0:v]$c[b];[1:v]$c[a];[b][a]hstack,format=yuv420p[v]" -map "[v]" "${ENC[@]}" "$5.tmp.mp4" && mv "$5.tmp.mp4" "$5"
}
still() {  # <clip> <w:h:x:y> <frame> <out png>
  "${FF[@]}" -i "$1" -vf "select=eq(n\,$3),crop=$2,scale=iw*3:ih*3:flags=neighbor" -frames:v 1 -update 1 "$4"
}
n=0; bad=0
for s in 42 43 44; do
  b=$D/base-s$s-k25.mp4; [ -s "$b" ] || { echo "T1936 SHEET no base clip of seed $s"; continue; }
  tf=$(teeth_frame $s); kf=$(knit_frame $s)
  for f in "$D"/*-s$s-k25.mp4; do
    name=$(basename "$f" -k25.mp4); arm=${name%-s$s}
    [ -s "$P/c/$name-teeth.png" ] || still "$f" $MOUTH "$tf" "$P/c/$name-teeth.png" || bad=$((bad + 1))
    [ -s "$P/c/$name-knit.png" ] || still "$f" $KNIT "$kf" "$P/c/$name-knit.png" || bad=$((bad + 1))
    [ "$arm" = base ] && continue
    if [ ! -s "$P/v/$name.mp4" ]; then
      "${FF[@]}" -i "$b" -i "$f" -filter_complex "[0:v]format=gbrp,setpts=N/(24*TB),split[b0][b1];[1:v]format=gbrp,setpts=N/(24*TB),split[a0][a1];[b1]$DF[bd];[a1]$DF[ad];[b0][a0]hstack[top];[bd][ad]hstack[bot];[top][bot]vstack,format=yuv420p[v]" \
        -map "[v]" "${LIM[@]}" "${ENC[@]}" "$P/v/$name.tmp.mp4" && mv "$P/v/$name.tmp.mp4" "$P/v/$name.mp4" || { echo "T1936 SHEET FAIL $name"; bad=$((bad + 1)); }
    fi
    [ -s "$P/c/$name-teeth.mp4" ] || pair "$b" "$f" $MOUTH $((tf - 24)) "$P/c/$name-teeth.mp4" || bad=$((bad + 1))
    [ -s "$P/c/$name-knit.mp4" ] || pair "$b" "$f" $KNIT 194 "$P/c/$name-knit.mp4" || bad=$((bad + 1))
    n=$((n + 1))
  done
done
echo "T1936 SHEET done pairs $n bad $bad at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
[ "$bad" = 0 ]
