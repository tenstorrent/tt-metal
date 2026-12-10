#!/bin/bash
# pairs1677.sh <seed>...: side-by-side pair per seed, the author's branch (this task's clip) left, ours as served
# (task 1668's clip) right, both from the raw export of the lossless frames, labelled, 1280 px wide.
# Layout of task 1668's pairs: each column 640x1120 under a 36 px label strip. Always exits 0; a line per seed.
# PAIR_TEST=<left.mp4> makes one 1 s test pair of the first seed into the test folder.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
CPU=$P/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
Q=/home/smarton/fasth3/data/t1677/post
O=/home/smarton/fasth3/private/flash/firstlast-rung-shapes/sweep1668/t1677
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
W=$Q/pairs
LIM=""
if [ -n "${PAIR_TEST:-}" ]; then O=$W/test; LIM="-t 1"; fi
mkdir -p "$O" "$W" || { echo "pairs1677: cannot make $O"; exit 0; }
kmin() {  # lowest of kept_25/50/75/100 of a bgkept json, 3 decimals; "?" when unreadable
  "$PY" -I -c '
import json,sys
try:
    d=json.load(open(sys.argv[1])); print("%.3f" % min(d[k] for k in ("kept_25","kept_50","kept_75","kept_100")))
except Exception: print("?")' "$1" 2>/dev/null || echo "?"
}
for s in "$@"; do
  n=fl1677a-ex4s-z768x1344-n243-f6-e-s$s
  a=${PAIR_TEST:-$Q/clips/$n-raw.mp4}
  b=/home/smarton/fasth3/data/t1668/post/qual/1668-s$s/clips/fl1668-s-ex4s-z768x1344-n243-f6-e-s$s-raw.mp4
  o=$O/s$s-author-vs-served.mp4
  if [ ! -s "$a" ]; then echo "pair s$s: no clip of the branch ($a)"; continue; fi
  if [ ! -s "$b" ]; then echo "pair s$s: no clip of ours ($b)"; continue; fi
  ka=$(kmin "$Q/kept/$n.json"); kb=$(kmin "/home/smarton/fasth3/data/t1668/post/qual/1668-s$s/kept/fl1668-s-ex4s-z768x1344-n243-f6-e-s$s.json")
  printf '%s' "Author branch 4bf18ea, seed $s, kept_min $ka" > "$W/l-$s.txt"
  printf '%s' "Ours as served, seed $s, kept_min $kb" > "$W/r-$s.txt"
  col() { echo "scale=640:1120:flags=bicubic,pad=640:1156:0:36:black,drawtext=fontfile=$FONT:textfile=$1:x=10:y=8:fontsize=20:fontcolor=white"; }
  "$CPU" ffmpeg -nostdin -hide_banner -loglevel error -y -threads 4 -i "$a" -i "$b" $LIM \
    -filter_complex "[0:v]$(col "$W/l-$s.txt")[l];[1:v]$(col "$W/r-$s.txt")[r];[l][r]hstack=inputs=2[v]" \
    -map "[v]" -an $X264 "$o.tmp.mp4" > "$W/ffmpeg-$s.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -s "$o.tmp.mp4" ]; then
    mv -f "$o.tmp.mp4" "$o"
    # still sheet for the look: frames 0, 60, 121, 182, 242 of the pair
    [ -n "$LIM" ] || "$CPU" ffmpeg -nostdin -hide_banner -loglevel error -y -i "$o" \
      -vf "select='eq(n\,0)+eq(n\,60)+eq(n\,121)+eq(n\,182)+eq(n\,242)',scale=480:-2,tile=5x1" -frames:v 1 "$W/s$s-sheet.png" >> "$W/ffmpeg-$s.log" 2>&1
    echo "pair s$s: $o ($(stat -c %s "$o") bytes; left kept_min $ka, right $kb)"
  else
    rm -f "$o.tmp.mp4"; echo "pair s$s: ffmpeg failed rc=$rc: $(tail -n 2 "$W/ffmpeg-$s.log" | tr '\n' ' ' | cut -c1-200)"
  fi
  [ -z "${PAIR_TEST:-}" ] || break
done
exit 0
