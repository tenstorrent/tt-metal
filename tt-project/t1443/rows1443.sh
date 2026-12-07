#!/bin/bash
# task 1443: export, looks, then rows of the two-pass arms of old Eros (label P) against one pass as served (S: task
# 1424's 4 s clips of blx04 job 461, the same tree 74d30a3909cd and the same export line). CPU only: no device, no model.
# usage: tt-project/harness/bin/fasth3-cpu bash tt-project/t1443/rows1443.sh
# Same seed, not the same noise: the two-pass recipe draws its start noise at the small size. PSNR and PCC against S
# are a first pass on different noise: reported, not a gate (RULE.txt). Each step is skipped when its file exists.
set -u
P=/home/smarton/fasth3/tt-metal
D=$P/tt-project/t1443 D24=$P/tt-project/t1424
R=/home/smarton/fasth3/data/t1443
OUTD=/home/smarton/fasth3/private/blur-olderos/twopass/t1443
CL=$OUTD/clips PR=$OUTD/pairs SH=$OUTD/sheets T=$OUTD/tools
SC=/home/smarton/fasth3/private/blur-olderos/regress/clips
PY="$P/python_env/bin/python -I"
CR=/home/smarton/chat-run PIC=$CR/chili/ex4-first.jpg
CPU=/home/smarton/fasth3/data/t1417/bf/ex4-s44-f107-card-olderos/ex4-s44-f107-card-olderos.mp4
ROWS=$OUTD/rows.jsonl
F=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf
FF=(ffmpeg -v error -y -threads 4 -filter_threads 4)
DIFF="format=gbrp,tblend=all_mode=difference,lutrgb=r=val*8:g=val*8:b=val*8,format=yuv420p"
dt() { echo "drawtext=fontfile=$F:text='$1':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6"; }
pair() { # clip A, clip B, label A, label B, out: A | B (each 640x366) with their frame differences x8 under them
  [ -s "$5" ] && { echo "have $5"; return 0; }
  "${FF[@]}" -i "$1" -i "$2" -an -filter_complex "
[0:v]split=2[a0][a1];[1:v]split=2[b0][b1];
[a0]scale=640:366:flags=lanczos,$(dt "$3")[ta];[b0]scale=640:366:flags=lanczos,$(dt "$4")[tb];
[a1]$DIFF,scale=640:366:flags=lanczos,$(dt "$3, frame difference x8")[da];
[b1]$DIFF,scale=640:366:flags=lanczos,$(dt "$4, frame difference x8")[db];
[ta][tb]hstack=inputs=2[t];[da][db]hstack=inputs=2[d];[t][d]vstack=inputs=2:shortest=1" \
    -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -r 24 -f mp4 "$5.tmp" && mv "$5.tmp" "$5" && echo "made $5"
}
mkdir -p $SH $T $PR
bash $D/post1443.sh export P || exit 1
arms=()
for a in 2pE 2pEh 2pL; do [ -s $CL/P-ex4-4-$a-s44.mp4 ] && arms+=($a); done
echo "arms with a seed-44 clip at 4 s: ${arms[*]:-none}"
[ ${#arms[@]} -gt 0 ] || { echo "no two-pass 4 s clip was exported: read $R/out/P/renders.jsonl and the .error files"; exit 4; }

# 1. Looks first: pairs with the difference videos under them, the 2x fur crops, the head crops of frames 0-8 and the
#    difference sheet (whole frame, where a clip moves or flickers).
items=() all=() lum=()
for s in 44 42 43; do
  S=$SC/S-ex4-4-srv-s$s.mp4
  fur=("S one pass=$S") hd=("S-s$s=$S")
  items+=("S-ex4-4-srv-s$s=$S"); all+=("$S"); lum+=("S-s$s=$S")
  for a in "${arms[@]}"; do
    c=$CL/P-ex4-4-$a-s$s.mp4
    [ -s $c ] || continue
    pair $S $c "S one pass s$s" "$a two-pass s$s (same seed, other noise)" $PR/pair-S-$a-s$s.mp4
    fur+=("$a two-pass=$c"); hd+=("$a-s$s=$c"); lum+=("$a-s$s=$c"); all+=("$c")
    items+=("$a-ex4-4-dev-s$s=$c" "$a-ex4-4-dev-s$s~S=$c@S-ex4-4-srv-s$s")
  done
  if [ $s = 44 ] && [ -s $CPU ]; then
    fur+=("authors CPU card=$CPU"); hd+=("CPUcard-s44=$CPU"); lum+=("CPUcard-s44=$CPU"); all+=("$CPU")
    items+=("CPUcard-ex4-4-card-s44=$CPU")
    for a in "${arms[@]}"; do
      [ -s $CL/P-ex4-4-$a-s44.mp4 ] && pair $CPU $CL/P-ex4-4-$a-s44.mp4 "authors CPU card two-pass s44" "$a device two-pass s44" $PR/pair-CPUcard-$a-s44.mp4
    done
  fi
  TTC=$CR/cb/b1/ttc-s$s.mp4
  items+=("ttc-s$s=$TTC")
  [ -s $SH/fur-s$s.png ] || $PY $D24/sheets1424.py $SH/fur-s$s.png 8,24,96 "${fur[@]}" "TT Console=$TTC" | cut -c1-160
  [ -s $SH/head-s$s.png ] || $PY $D/looks1443.py head $OUTD/head.jsonl $SH/head-s$s.png "${hd[@]}" | cut -c1-400
  [ -s $SH/diff-s$s.png ] || $PY $D/looks1443.py diff $SH/diff-s$s.png 8,24,48,96 "${hd[@]}" | cut -c1-160
done

# 2. The rows.
$PY $D24/measure1424.py $ROWS "${items[@]}" | cut -c1-400
[ -s $T/first.txt ] || $PY $CR/first.py "${all[@]}" > $T/first.txt 2>&1
[ -s $T/perframe.txt ] || BOX=100,330,320,240 MARGIN=16 $PY $CR/perframe.py $PIC "${all[@]}" > $T/perframe.txt 2>&1
[ -s $T/bgkept.txt ] || $PY $CR/bgkept.py "${all[@]}" > $T/bgkept.txt 2>&1
[ -s $T/cadence.txt ] || $PY $CR/cadence.py "${all[@]}" > $T/cadence.txt 2>&1
[ -s $T/swim.jsonl ] || $PY $CR/swim.py "${all[@]}" > $T/swim.jsonl 2> $T/swim.err
[ -s $T/luma.jsonl ] || $PY $D24/luma1424.py $OUTD/luma all pic:start=$PIC "${lum[@]}" > $T/luma.jsonl 2> $T/luma.err
$PY $D24/table1424.py $ROWS $(ls $R/out/*/renders.jsonl 2>/dev/null) > $OUTD/table.txt 2>&1
$PY $D/judge1443.py $OUTD "${arms[@]}" 2>&1 | tee $OUTD/judge.txt
echo "rows1443 done: $OUTD (judge.txt, table.txt, sheets/, pairs/, clips/, tools/)"
