#!/bin/bash
# t940, after a length's clips exist: first-pass numbers, reference fidelity, motion, the side-by-side sheet, the
# VBench list and the served-export audio for one length.
#   tt-project/harness/bin/fasth3-cpu bash tt-project/t940/post940.sh <frames>      (T940_O: another out folder)
# Clips are <mode>_<case>_s<seed>_<arm>.mp4 (mode t2v = text job, fl2v = image job; arm `off` = no cache, else the
# MINIMAX_H3_STEP_CACHE threshold). Written into the out folder: firstpass.txt (per clip: PSNR against the uncached
# clip, loudness and true peak of the clip's own audio), ref.txt (image jobs: PSNR of the first and last frame against
# the two input images, cover-cropped to the clip's size), motion.txt, vb.list (off and 0.06276, for
# fasth3-score --list), audio.json (audio940.py). Into the sheet folder: over_<case>.png (6 frames, one column per
# arm, uncached first), det_<case>.png (3 frames, the same 384x384 window at full size), sbs_<case>.mp4 (the arms side
# by side, the uncached clip's audio).
set -o pipefail
FR=${1:?frames}
D=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$D/../.." && pwd)
O=${T940_O:-/home/smarton/fasth3/data/t940/out/f$FR}; P=${T940_P:-/home/smarton/fasth3/private/t940-stepcache-mystic-full/f$FR}
CASES=${T940_CASES:-/home/smarton/fasth3/data/t769/cases}
mkdir -p "$P" $O/vb; : > $O/firstpass.txt; : > $O/vb.list; : > $O/ref.txt
# the speed table goes out first (once per length): the checks below take an hour and more
[ -e $O/speed.noted ] || { python3 -I $D/speed940.py $FR > $O/speed.txt 2>&1 && ttp note "$(cat $O/speed.txt)" && touch $O/speed.noted; }
# the four dimensions task 774 judged (dynamic_degree left out: 19 min a clip)
DIMS=subject_consistency,background_consistency,motion_smoothness,imaging_quality
ff() { ffmpeg -nostdin -hide_banner -y -threads 4 "$@"; }
psnr() { sed -n 's/.*average:\([0-9.a-z]*\).*/\1/p' | tail -1; }
cover="scale=1344:768:force_original_aspect_ratio=increase,crop=1344:768"
step=$(((FR - 1) / 5)); d1=$((FR / 8)); d2=$((FR / 2)); d3=$((FR * 7 / 8)); names=
for ref in $O/*_off.mp4; do
  [ -r "$ref" ] || continue
  b=$(basename $ref _off.mp4); mode=${b%%_*}; case=${b#*_}; case=${case%%_*}
  ins=(-i $ref); names=off; n=1; sc=; cr=; ss=; la=; lb=; lc=
  for f in $O/${b}_*.mp4; do
    a=$(basename $f .mp4); a=${a#${b}_}
    [ $a = off ] || [ $a = 0.06276 ] && echo "$f ${b}_$a $DIMS $O/vb/${b}_$a.log" >> $O/vb.list
    au=$(ff -i $f -map 0:a:0 -af ebur128=peak=true -f null - 2>&1 | awk '/Summary:/{s=1} s&&$1=="I:"{i=$2} s&&$1=="Peak:"{p=$2} END{print i+0, p+0}')
    ps=ref
    if [ $a != off ]; then
      ps=$(ff -i $f -i $ref -lavfi '[0:v][1:v]psnr' -f null - 2>&1 | psnr)
      ins+=(-i $f); names="$names $a"; n=$((n + 1))
    fi
    echo "$b $a psnr=$ps lufs=${au% *} peak_db=${au#* }" >> $O/firstpass.txt
    if [ $mode = fl2v ]; then
      r1=$(ff -i $f -i $CASES/${case}_first.jpg -lavfi "[0:v]select='eq(n\,0)'[a];[1:v]$cover[b];[a][b]psnr" -frames:v 1 -f null - 2>&1 | psnr)
      r2=$(ff -i $f -i $CASES/${case}_last.jpg -lavfi "[0:v]select='eq(n\,$((FR - 1)))'[a];[1:v]$cover[b];[a][b]psnr" -frames:v 1 -f null - 2>&1 | psnr)
      echo "$b $a first_psnr=$r1 last_psnr=$r2" >> $O/ref.txt
    fi
  done
  [ $n -ge 2 ] || continue
  for i in $(seq 0 $((n - 1))); do
    sc="$sc[$i:v]scale=384:216[a$i];"; cr="$cr[$i:v]crop=384:384:480:192[b$i];"; ss="$ss[$i:v]scale=672:384[c$i];"
    la="$la[a$i]"; lb="$lb[b$i]"; lc="$lc[c$i]"
  done
  ff "${ins[@]}" -filter_complex "${sc}${la}hstack=inputs=$n,select='not(mod(n\,$step))',tile=1x6" -vsync vfr -frames:v 1 $P/over_$b.png 2>/dev/null
  ff "${ins[@]}" -filter_complex "${cr}${lb}hstack=inputs=$n,select='eq(n\,$d1)+eq(n\,$d2)+eq(n\,$d3)',tile=1x3" -vsync vfr -frames:v 1 $P/det_$b.png 2>/dev/null
  ff "${ins[@]}" -filter_complex "${ss}${lc}hstack=inputs=$n[o]" -map '[o]' -map '0:a?' -c:v libx264 -crf 20 -preset veryfast -pix_fmt yuv420p -c:a copy $P/sbs_$b.mp4 2>/dev/null
  echo "[t940] sheet $b: columns $names"
done
cat > $P/README.txt <<TXT
Mystic Full (v1nm = the MysticXXX LoRA at 0.75 in 10Eros-Max Non-Turbo, mode h3-10eros-max-mystic-nt, 50 steps, 1344x768, $FR frames) with the step cache, task 940.
Columns left to right: off (no cache), then MINIMAX_H3_STEP_CACHE threshold 0.06276.
t2v_* = text jobs, fl2v_* = image jobs (first and last frame given). over_*: frames 0,$step,..,$((5 * step)) at 384x216;
det_*: frames $d1,$d2,$d3, window 384x384 at (480,192), full size; sbs_*: the clips side by side with the uncached audio.
TXT
bash $ROOT/tt-project/t774/motion774.sh $O > $O/motion.txt.tmp && mv $O/motion.txt.tmp $O/motion.txt
T940_O=$O $ROOT/python_env/bin/python -I $D/audio940.py $FR || echo "[t940] audio940.py failed rc=$?"
echo "[t940] post done f$FR: $(wc -l < $O/firstpass.txt) clips, $(wc -l < $O/vb.list) for VBench"
