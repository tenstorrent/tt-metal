#!/bin/bash
# t1440 pair videos (CPU only): pairs1440.sh <clips dir> <out dir> [<length> ...]
# Per seed and length two files, columns left to right NOV (task #790's clip of 11-27) | S (today as served) | L (6 s only:
# the request of 11-29..12-03), colour on top and under each its own frame-to-frame difference (luma, x8):
#   f<frames>-s<seed>.mp4      whole frame, 672x384 per column
#   win-f<frames>-s<seed>.mp4  the subject window of RULE.txt at 2x (640x480 per column, nearest neighbour)
C=$1; O=$2; shift 2; LENS=${*:-243 158}
W=/home/smarton/fasth3/tt-metal/tt-project/t1440/windows.json
mkdir -p "$O"
for F in $LENS; do for S in 0 1 2 3 4; do
  IN=(-i /home/smarton/fasth3/data/t790/out/eros4_f$F/seed$S.mp4); n=1
  for A in S L; do [ -s "$C/$A-f$F-s$S.uf20.mp4" ] && { IN+=(-i "$C/$A-f$F-s$S.uf20.mp4"); n=$((n + 1)); }; done
  [ $n -ge 2 ] || { echo "PAIR f$F s$S: no clip of today"; continue; }
  read -r X Y BW BH < <(python3 -I -c "import json,sys; print(*json.load(open(sys.argv[1]))[sys.argv[2]])" "$W" "f$F-s$S")
  for KIND in whole win; do
    if [ $KIND = whole ]; then pre="scale=672:384"; out="$O/f$F-s$S.mp4"; else pre="crop=$BW:$BH:$X:$Y,scale=$((2 * BW)):$((2 * BH)):flags=neighbor"; out="$O/win-f$F-s$S.mp4"; fi
    [ -s "$out" ] && continue
    fc=; top=; bot=
    for i in $(seq 0 $((n - 1))); do
      fc="$fc[$i:v]format=yuv420p,$pre,split=2[c$i][e$i];[e$i]tblend=all_mode=difference,lutyuv=y='clip(val*8,0,255)':u=128:v=128[d$i];"
      top="$top[c$i]"; bot="$bot[d$i]"
    done
    fc="$fc${top}hstack=inputs=$n[t];${bot}hstack=inputs=$n[b];[t][b]vstack=shortest=1[v]"
    ffmpeg -v error -y -threads 4 "${IN[@]}" -filter_complex "$fc" -map "[v]" -an -c:v libx264 -preset veryfast -crf 14 -pix_fmt yuv420p "$out.tmp.mp4" < /dev/null \
      && mv "$out.tmp.mp4" "$out" || { echo "PAIR f$F s$S $KIND: ffmpeg failed"; rm -f "$out.tmp.mp4"; }
  done
  echo "PAIR f$F s$S: $n columns"
done; done
echo "PAIRS1440 done: $(ls "$O" | grep -c mp4) files in $O"
