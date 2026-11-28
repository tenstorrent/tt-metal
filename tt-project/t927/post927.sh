#!/bin/bash
# t927, after the chain (from t774's post774.sh): first-pass numbers, the side-by-side sheet and the VBench list
# for one out folder.
#   fasth3-cpu bash post927.sh <out folder> <sheet folder> <frames per clip> "<what the clips are>"
# Clips are <case>_<arm>.mp4, arm `off` the uncached one. Per case: a line per clip in firstpass.txt (PSNR against
# the uncached clip; of the clip's own audio: loudness, true peak, noise floor and flat factor, which is above 0
# when samples sit at the peak, i.e. clipping) and in vb.list (for fasth3-score --list), and in the sheet folder
# over_<case>.png (7 frames, one column per arm, uncached first), det_<case>.png (3 frames, the same 384x384 window
# at full size) and sbs_<case>.mp4 (the arms side by side, the uncached clip's audio).
set -o pipefail
O=${1:?out folder}; P=${2:?sheet folder}; F=${3:?frames per clip}; WHAT=${4:-MiniMax H3 50-step step cache (task 927)}
S=$(((F - 1) / 6)); D1=$((F / 8)); D2=$((F / 2)); D3=$((F * 7 / 8))
mkdir -p "$P" $O/vb; : > $O/firstpass.txt; : > $O/vb.list
ff() { ffmpeg -nostdin -hide_banner -y -threads 4 "$@"; }
for ref in $O/*_off.mp4; do
  [ -r "$ref" ] || continue
  b=$(basename $ref _off.mp4); ins=(-i $ref); names=off; n=1; sc=; cr=; ss=; la=; lb=; lc=
  for f in $O/${b}_*.mp4; do
    a=$(basename $f .mp4); a=${a#${b}_}
    case $a in *.part) continue;; esac
    echo "$f ${b}_$a - $O/vb/${b}_$a.log" >> $O/vb.list
    au=$(ff -i $f -map 0:a:0 -af ebur128=peak=true,astats=measure_perchannel=none -f null - 2>&1 | awk '
      /Noise floor dB:/{nf=$NF} /Flat factor:/{fl=$NF} /Summary:/{s=1} s&&$1=="I:"{i=$2} s&&$1=="Peak:"{p=$2}
      END{print "lufs=" i+0, "peak_db=" p+0, "noise_floor_db=" nf, "flat=" fl+0}')
    ps=ref
    if [ $a != off ]; then
      ps=$(ff -i $f -i $ref -lavfi '[0:v][1:v]psnr' -f null - 2>&1 | sed -n 's/.*average:\([0-9.a-z]*\).*/\1/p' | tail -1)
      ins+=(-i $f); names="$names $a"; n=$((n + 1))
    fi
    echo "$b $a psnr=$ps $au" >> $O/firstpass.txt
  done
  [ $n -ge 2 ] || continue
  for i in $(seq 0 $((n - 1))); do
    sc="$sc[$i:v]scale=384:216[a$i];"; cr="$cr[$i:v]crop=384:384:480:192[b$i];"; ss="$ss[$i:v]scale=672:384[c$i];"
    la="$la[a$i]"; lb="$lb[b$i]"; lc="$lc[c$i]"
  done
  ff "${ins[@]}" -filter_complex "${sc}${la}hstack=inputs=$n,select='not(mod(n\,$S))',tile=1x7" -vsync vfr -frames:v 1 $P/over_$b.png 2>/dev/null
  ff "${ins[@]}" -filter_complex "${cr}${lb}hstack=inputs=$n,select='eq(n\,$D1)+eq(n\,$D2)+eq(n\,$D3)',tile=1x3" -vsync vfr -frames:v 1 $P/det_$b.png 2>/dev/null
  ff "${ins[@]}" -filter_complex "${ss}${lc}hstack=inputs=$n[o]" -map '[o]' -map '0:a?' -c:v libx264 -crf 20 -preset veryfast -pix_fmt yuv420p -c:a copy $P/sbs_$b.mp4 2>/dev/null
  echo "[t927] sheet $b: columns $names"
done
echo "$WHAT. Columns left to right: $names (off = no cache, MINIMAX_H3_STEP_CACHE=0; default = the variable unset; a number = its threshold). over_*: every ${S}th frame from 0 at 384x216; det_*: frames $D1, $D2, $D3, window 384x384 at (480,192), full size; sbs_*: the clips side by side, the uncached clip's audio." > $P/README.txt
