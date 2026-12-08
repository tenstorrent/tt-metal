#!/bin/bash
# Task 1513: measures of the clips listed in clips1513.lst ("name|source", source = 1344x768x107 yuv420p file or mp4), the same
# measures as post1437.sh (first1420 -> sign-text/leaves flicker, crisp.py band c, x8 difference video, crops). CPU only through fasth3-cpu.
# Output under /home/smarton/fasth3/private/mystic-ref (clips/ diff/ crops/ rows/). A step whose output exists is skipped.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1437; L=$ROOT/tt-project/t1513/clips1513.lst
P=/home/smarton/fasth3/private/mystic-ref; CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; CHILI=$CHAT/cb/chstill/chlk-s44.mp4
CRISP=/home/smarton/fasth3/private/sharp-chili/crisp.py
PY=$ROOT/python_env/bin/python; CPU=$ROOT/tt-project/harness/bin/fasth3-cpu; export TTP_TASK_ID=1513
X264=(-c:v libx264 -preset veryfast -crf 17 -x264-params mbtree=0 -pix_fmt yuv420p -r 24)
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf
mkdir -p "$P"/{clips,diff,crops,rows,log}
say() { echo "$(date -u +%FT%TZ) $*" >> "$P/log/post1513.log"; }
cpu() { "$CPU" "$@" < /dev/null; }
dt() { echo "drawtext=fontfile=$FONT:text='$1':x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6"; }
names=()
while IFS='|' read -r n s; do
  [ -n "$n" ] || continue; c=$P/clips/$n.mp4
  if [ ! -s "$c" ]; then
    [ -s "$s" ] || { say "$n: no source $s yet"; continue; }
    case $s in
      *.yuv) [ "$(stat -c %s "$s")" = $((1344 * 768 * 3 / 2 * 107)) ] || { say "FAILED $n: $s is not 107 frames"; continue; }
             cpu ffmpeg -v error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -framerate 24 -i "$s" -an "${X264[@]}" "$c.tmp.mp4" && mv "$c.tmp.mp4" "$c" || { say "FAILED $n export"; continue; } ;;
      *) cp "$s" "$c.tmp.mp4" && mv "$c.tmp.mp4" "$c" ;;
    esac
    say "clip $n from $s"
  fi
  names+=("$n")
done < "$L"
for n in "${names[@]}"; do
  c=$P/clips/$n.mp4; r=$P/rows/$n
  if [ ! -s "$P/diff/$n-stack.mp4" ]; then
    cpu ffmpeg -v error -y -threads 4 -filter_threads 4 -i "$c" -an -filter_complex "
[0:v]format=gbrp,split=3[c][a][b];
[b]tpad=start=1:start_mode=clone[bd];
[a][bd]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8,split=2[d1][d2];
[c]$(dt "$n")[ct];
[d2]$(dt "$n frame difference x8")[dl];
[ct][dl]vstack=inputs=2:shortest=1[s]" -map "[d1]" "${X264[@]}" "$P/diff/$n-diff.tmp.mp4" -map "[s]" "${X264[@]}" "$P/diff/$n-stack.tmp.mp4" \
      && mv "$P/diff/$n-diff.tmp.mp4" "$P/diff/$n-diff.mp4" && mv "$P/diff/$n-stack.tmp.mp4" "$P/diff/$n-stack.mp4" || say "FAILED $n diff video"
  fi
  [ -s "$r.first.txt" ] || { cpu "$PY" -I "$ROOT/tt-project/t1420/first1420.py" "$c" > "$r.first.tmp" && mv "$r.first.tmp" "$r.first.txt" || say "FAILED $n first"; }
  grep -q "\"$n\"" "$P/rows/crisp.jsonl" 2>/dev/null || { cpu env WIN="eyes:310,395,140,70;quill:250,328,200,72" "$PY" -I "$CRISP" "$PIC" "$P/rows/crisp.jsonl" "$n=$c" >> "$P/rows/crisp.txt" || say "FAILED $n crisp"; }
done
# crops (looked at first) for the arms of one seed beside each other: pass names as args when wanted: crops.sh
args=(); for n in "${names[@]}"; do args+=("$n=$P/clips/$n.mp4"); done
[ -z "${CROPS:-}" ] || cpu "$PY" -I "$T/crops1437.py" "$PIC" "$P" "$CHILI" "${args[@]}" > "$P/log/crops1513.out" 2>&1
say "post1513 over: ${names[*]}"
