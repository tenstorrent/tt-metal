#!/bin/bash
# task 1623: review videos and crops for the fp32 camera check (made from tt-project/t1577/pairs1577.sh).
#   tt-project/harness/bin/fasth3-cpu bash tt-project/t1623/pairs1623.sh [OUTDIR [FPARM]]
#   OUTDIR default: /home/smarton/fasth3/private/flash/camera-fp32; FPARM default flashofp10 (the right column's arm)
# Per seed (42 43 45): pair-s<seed>.mp4 = arm O (left) | the fp32 arm (right), each column the colour video with
# its difference video under it (task 1536's method, tt-project/t1536/read1536.sh step 4: frame minus the frame
# before, absolute per colour channel, x8), and crops-s<seed>-<arm>.png = the sign crop at 6 frames, 2x.
# Serial, no background jobs. Pair export: task 1536's one encode line (read1536.sh line 33).
set -u
D=/home/smarton/fasth3/data/t1623/clips
OUT=${1:-/home/smarton/fasth3/private/flash/camera-fp32}
FPARM=${2:-flashofp10}
SEEDS=(42 43 45)
ARMS=(armo fp32)                        # column order, left to right
FRAMES=(0 24 96 132 216 242)
CW=672; CH=384                          # 2 columns of 672 = 1344 px (an exact half of the 1344x768 frame)
FF=/usr/bin/ffmpeg
[ -x "$FF" ] || FF=$(command -v ffmpeg) || { echo "no ffmpeg"; exit 1; }
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf

case "$OUT" in /home/smarton/chat-run*) echo "refusing to write under $OUT"; exit 1;; esac
mkdir -p "$OUT" || exit 1

run() { "$FF" -threads 4 -nostdin -loglevel error -y -filter_threads 4 -filter_complex_threads 4 "$@"; }

HAVE_DT=0
"$FF" -hide_banner -filters 2>/dev/null | grep -q drawtext && HAVE_DT=1
# lab TEXT SIZE: ",drawtext=..." for a filter chain, or nothing if drawtext is missing. TEXT has no colon, comma or quote.
lab() {
  [ "$HAVE_DT" = 1 ] || return 0
  local f=""; [ -f "$FONT" ] && f="fontfile=$FONT:"
  echo ",drawtext=${f}text='$1':x=8:y=8:fontsize=$2:fontcolor=white:box=1:boxcolor=black@0.6"
}
clip_of() {   # arm seed
  case "$1" in
    armo)   echo "$D/flasho10/flasho10-ex4s-n243-f6-a-s$2.mp4";;
    fp32)   echo "$D/$FPARM/$FPARM-ex4s-n243-f6-a-s$2.mp4";;
  esac
}
title() {
  case "$1" in
    armo)   echo "arm O";;
    fp32)   case "$FPARM" in *ff*) echo "fp32 attention + feed-forward";; *) echo "fp32 attention";; esac;;
  esac
}

made=0; failed=0; MISSING=(); MADE=()
for S in "${SEEDS[@]}"; do
  AVAIL=()
  for arm in "${ARMS[@]}"; do
    f=$(clip_of "$arm" "$S")
    if [ -s "$f" ]; then AVAIL+=("$arm"); else echo "missing clip: $f ($arm s$S)"; MISSING+=("$f"); fi
  done

  # sign crops, one PNG strip per clip: x 0..640, y 0..224 of the full frame, 2x, frames left to right
  for arm in "${AVAIL[@]}"; do
    f=$(clip_of "$arm" "$S")
    g="[0:v]scale=1344:768:flags=lanczos,format=rgb24,split=${#FRAMES[@]}"
    for i in "${!FRAMES[@]}"; do g+="[x$i]"; done
    g+=";"
    ins=""
    for i in "${!FRAMES[@]}"; do
      k=${FRAMES[$i]}
      g+="[x$i]select='eq(n,$k)',setpts=PTS-STARTPTS,crop=640:224:0:0,scale=1280:448:flags=neighbor$(lab "$arm s$S frame $k" 20)[y$i];"
      ins+="[y$i]"
    done
    g+="${ins}hstack=inputs=${#FRAMES[@]}"
    o=$OUT/crops-s$S-$arm.png
    if run -threads 4 -i "$f" -filter_complex "$g" -frames:v 1 "$OUT/crops-s$S-$arm.tmp.png" && [ -s "$OUT/crops-s$S-$arm.tmp.png" ]; then
      mv "$OUT/crops-s$S-$arm.tmp.png" "$o"; made=$((made+1)); MADE+=("$o"); echo "made $o"
    else
      rm -f "$OUT/crops-s$S-$arm.tmp.png"; failed=$((failed+1)); echo "FAILED: $o"
    fi
  done

  # the pair: one column per clip that exists, colour video over its difference video
  n=${#AVAIL[@]}
  [ "$n" -gt 0 ] || { echo "no clip for s$S: no pair"; continue; }
  args=(); g=""; stack=""; j=0
  for arm in "${AVAIL[@]}"; do
    args+=(-threads 4 -i "$(clip_of "$arm" "$S")")
    g+="[$j:v]format=gbrp,split=3[c$j][a$j][b$j];"
    g+="[b$j]tpad=start=1:start_mode=clone[bd$j];"
    g+="[a$j][bd$j]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8,scale=$CW:$CH:flags=lanczos$(lab "difference to previous frame x8" 16)[d$j];"
    g+="[c$j]scale=$CW:$CH:flags=lanczos$(lab "$(title "$arm") s$S" 16)[t$j];"
    g+="[t$j][d$j]vstack=inputs=2:shortest=1[v$j];"
    stack+="[v$j]"
    j=$((j+1))
  done
  if [ "$n" -gt 1 ]; then g+="${stack}hstack=inputs=$n:shortest=1[out]"; out="[out]"; else g=${g%;}; out="[v0]"; fi
  o=$OUT/pair-s$S.mp4
  if run "${args[@]}" -filter_complex "$g" -map "$out" -an -threads 4 -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p \
       -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24 \
       "$OUT/pair-s$S.tmp.mp4" && [ -s "$OUT/pair-s$S.tmp.mp4" ]; then
    mv "$OUT/pair-s$S.tmp.mp4" "$o"; made=$((made+1)); MADE+=("$o"); echo "made $o (${AVAIL[*]})"
  else
    rm -f "$OUT/pair-s$S.tmp.mp4"; failed=$((failed+1)); echo "FAILED: $o"
  fi
done

{
  echo "pairs1623.sh, $(date '+%Y-%m-%d %H:%M %Z'), $("$FF" -version | head -1 | cut -c1-40)"
  echo
  echo "pair-s<seed>.mp4 (seeds 42 43 45): two columns side by side, 1344 px wide, each column 672 px wide."
  echo "  left: arm O (flasho10). right: $(title fp32) ($FPARM). Same noise per seed, same blx04 broker job."
  echo "  each column: the colour video on top, its difference video directly under it."
  echo "  difference video, as in task 1536 (tt-project/t1536/read1536.sh step 4): each frame minus the frame before it,"
  echo "  absolute per colour channel, times 8 (frame 0 is black)."
  echo "  export: libx264 veryfast crf 17 bframes=0 mbtree=0 yuv420p 24 fps tagged bt709/smpte170m/tv (task 1536's line)."
  if [ "$HAVE_DT" = 1 ]; then
    echo "  each column carries a label: the colour video its arm and seed, the difference video 'difference to previous frame x8'."
  else
    echo "  this ffmpeg has no drawtext: no labels on the videos or the crops; the column order above is the only key."
  fi
  echo "crops-s<seed>-<arm>.png (arms: armo, fp32): the sign crop, x 0..640 y 0..224 of the full 1344x768 frame, at 2x"
  echo "  (nearest neighbour), frames 0, 24, 96, 132, 216, 242 left to right, one strip per clip."
  echo
  echo "clips read:"
  echo "  armo: $D/flasho10/flasho10-ex4s-n243-f6-a-s{42,43,45}.mp4"
  echo "  fp32: $D/$FPARM/$FPARM-ex4s-n243-f6-a-s{42,43,45}.mp4"
  if [ "${#MISSING[@]}" -gt 0 ]; then echo "missing at this run:"; printf '  %s\n' "${MISSING[@]}"; else echo "no clip was missing at this run."; fi
  if [ "$failed" -gt 0 ]; then echo "ffmpeg failed on $failed output(s); see the run's log."; fi
} > "$OUT/README.txt"

echo "outputs made: $made, failed: $failed, missing clips: ${#MISSING[@]}; README $OUT/README.txt"
[ "$made" -gt 0 ] && exit 0
exit 1
