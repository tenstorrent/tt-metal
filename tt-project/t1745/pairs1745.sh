#!/bin/bash
# pairs1745.sh: task 1745's playable pairs for the three LightX2V rows: TT Console LightX2V left, our LightX2V 4 right,
# labelled, seeds 44, 42, 43; both sides from the files after the one encode step. No sound. CPU only, through fasth3-cpu.
set -u
R=/home/smarton/fasth3/tt-metal/tt-project
E=/home/smarton/fasth3/data/console-lines/enc
O=/home/smarton/fasth3/data/t1712/enc
# the folder the spec names (private/console-compare/lines-1213) is a link onto /mnt/MLPerf, which is full (100%, mkdir fails
# with "No space left on device" at 00:52 PST 12-13); the pairs go to a folder of their own on /home instead
OUT=/home/smarton/fasth3/private/console-lines-1213
mkdir -p "$OUT"
F=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
pair() { # name, console clip, our clip, left label, right label
  [ -s "$OUT/$1.mp4" ] && { echo "have $1"; return 0; }
  [ -s "$2" ] && [ -s "$3" ] || { echo "MISSING $1: $2 $3"; return 1; }
  D="drawtext=fontfile=$F:x=12:y=12:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:text="
  "$R/harness/bin/fasth3-cpu" ffmpeg -nostdin -v error -y -i "$2" -i "$3" -filter_complex \
    "[0:v]scale=960:548,setsar=1,${D}'$4'[l];[1:v]scale=960:548,setsar=1,${D}'$5'[r];[l][r]hstack=shortest=1[v]" \
    -map "[v]" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -threads 4 "$OUT/$1.tmp.mp4" \
    && mv "$OUT/$1.tmp.mp4" "$OUT/$1.mp4" && echo "made $1 $(date +%H:%M:%S)" || { rm -f "$OUT/$1.tmp.mp4"; echo "FAILED $1"; }
}
for s in 44 42 43; do
  pair "pair-start-picture-s$s" "$E/ttc-lx-ex4s-a-s$s.mp4" "$O/t1712lx-served-lex4s-n243-f4-a-s$s.mp4" "TT Console LightX2V, start picture, seed $s" "ours LightX2V 4, start picture, seed $s"
  pair "pair-first-last-s$s" "$E/ttc-lx-ex4s-e-s$s.mp4" "$O/t1712lx-served-lex4s-n243-f4-e-s$s.mp4" "TT Console LightX2V, first+last, seed $s" "ours LightX2V 4, first+last, seed $s"
  pair "pair-text-s$s" "$E/ttc-lx-mos-t-s$s.mp4" "$O/t1712lx-served-lmos-n243-f4-t-s$s.mp4" "TT Console LightX2V, text, seed $s" "ours LightX2V 4, text, seed $s"
done
ls "$OUT" | grep -c "^pair-.*mp4$"
echo PAIRS-END
