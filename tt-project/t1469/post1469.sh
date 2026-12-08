#!/usr/bin/env bash
# Task 1469, blx04, CPU only (each step through fasth3-cpu): the rows, frame sheets and diff videos of the reference
# at video shift 12, by task 1438's tools unchanged (rule: /home/smarton/fasth3/private/pulse/held-ref/RULE.txt and the
# 12-07 addendum of SETTINGS.txt there), beside the shift 6 reference of task 1438 and the device twin.
#   post1469.sh [FETCH_DIR]        OUT=<folder> TWIN=<device clip .yuv> REF6=<shift 6 reference .yuv> FRAMES=<count>
# FETCH_DIR holds ref.yuv and, once they are made, x0-f1.yuv .. x0-f4.yuv (raw yuv420p BT.601 limited, 1344x768),
# frames/ (lossless PNGs), record.json and yuv.sha256. A rerun makes everything again from the files that are there.
# It never writes into held-ref (the shift 6 run's folder).
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; E=$ROOT/tt-project/t1438; D=/home/smarton/fasth3/data/t1469
F=${1:-$D/ref-fetch}; O=${OUT:-/home/smarton/fasth3/private/pulse/held-ref-shift12}
E9=$ROOT/tt-project/t1469; O6=/home/smarton/fasth3/private/pulse/held-ref
REF6=${REF6:-/home/smarton/fasth3/data/t1438/ref-fetch/ref.yuv}
PY2=$ROOT/python_env/bin/python  # perframe.py, bands.py and rows1469.py (numpy, PIL), as task 1459 ran them
TWIN=${TWIN:-/home/smarton/fasth3/data/t1205/out/lxhl/lxhl-ex4s-n175-f4-e-s44.yuv}
N=${FRAMES:-175}; FRAME=1548288
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf
X264=(-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p
      -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24)
MASK=(TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}")
RAW=(-f rawvideo -pix_fmt yuv420p -s 1344x768 -framerate 24)
mkdir -p "$O" "$D/home"
run() { env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1469 "${MASK[@]}" "$ROOT/tt-project/harness/bin/fasth3-cpu" "$@" < /dev/null; }
say() { echo "[post1469 $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }
bad=0; fail() { say "FAILED: $*"; bad=1; }
dt() { echo "drawtext=fontfile=$FONT:text='$1':x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6"; }

[ -s "$F/ref.yuv" ] || { say "no $F/ref.yuv"; exit 2; }
[ -s "$TWIN" ] || { say "no twin $TWIN"; exit 2; }
[ -s "$REF6" ] || { say "no shift 6 reference $REF6"; exit 2; }
[ "$(readlink -f "$O")" != "$(readlink -f "$O6")" ] || { say "the out folder is the shift 6 run's"; exit 2; }
grep -q '"video_shift": 12.0' "$F/record.json" 2> /dev/null || { say "$F/record.json does not say video shift 12: nothing is measured"; exit 2; }
rm -f "$O/POST-DONE"

# 1. the files: sha256 as on the box, whole frames, and the PNG frames give the same raw frames
for s in yuv.sha256 ref.sha256; do
  [ -s "$F/$s" ] && { (cd "$F" && sha256sum -c --quiet "$s") && say "$s: equal to the box's" || fail "$s"; }
done
for y in "$F/ref.yuv" "$TWIN" "$REF6" "$F"/x0-f[0-9].yuv; do
  [ -e "$y" ] || continue
  [ "$(stat -L -c %s "$y")" = $((N * FRAME)) ] || fail "$y is not $N frames of 1344x768"
done
if [ "$(ls "$F/frames" 2> /dev/null | grep -c '^[0-9]*\.png$')" = "$N" ]; then
  run "$PY" -I "$E/yuv1438.py" "$F/frames" "$D/check-ref.yuv" > /dev/null && cmp -s "$D/check-ref.yuv" "$F/ref.yuv" \
    && say "ref.yuv equals the raw frames made here from the $N lossless PNG frames" || fail "ref.yuv against the PNG frames"
  rm -f "$D/check-ref.yuv"
fi

# 2. the held rows (pulse1432.py appends: start from an empty file), 3. the rows of the rule
LIST=$O/held.list
{ echo "ref|r3-cpu-fp32|4|$F/ref.yuv"; echo "twin|lightx2v-device|4|$TWIN"
  for k in 1 2 3 4; do [ -s "$F/x0-f$k.yuv" ] && echo "x0-f$k|r3-cpu-fp32-x0|$k|$F/x0-f$k.yuv"; done; } > "$LIST"
rm -f "$O/held.jsonl"
run "$PY" -I "$E/pulse1432.py" held "$O/held.jsonl" "$LIST" > "$O/held.log" 2>&1 || fail "held rows: $(tail -n 3 "$O/held.log")"
rm -f "$O/RANGES.txt" "$O/RANGES.txt.best"
run "$PY" -I "$E/rows1438.py" "$O/held.jsonl" "$O/ROWS.txt" "$O/RANGES.txt" > "$O/first-pass.txt" 2>&1 || fail "rows"
say "$(head -c 600 "$O/first-pass.txt")"
# 3b. beside shift 6: task 1438's rows as they stand, and its reference measured again here as a control of the tool
{ echo "ref|r3-cpu-fp32-shift6|4|$REF6"; echo "twin|lightx2v-device|4|$TWIN"; } > "$O/held-shift6-control.list"
rm -f "$O/held-shift6-control.jsonl"
run "$PY" -I "$E/pulse1432.py" held "$O/held-shift6-control.jsonl" "$O/held-shift6-control.list" > "$O/held-shift6-control.log" 2>&1 \
  && run "$PY" -I "$E/rows1438.py" "$O/held-shift6-control.jsonl" "$O/ROWS-shift6-control.txt" "$O/RANGES-shift6-control.txt" \
       > "$O/first-pass-shift6-control.txt" 2>&1 || fail "shift 6 control rows"
{ echo "HELD STEPS, video shift 12 (task 1469) beside video shift 6 (task 1438): the authors' code, float32, host CPU,"
  echo "seed 44, $N frames, 1344x768, the device clip's start noise; the twin is the device clip (video shift 6)."
  echo "W = whole frame at half size; M = fur window x 100, y 330, 320x240 at full size; a step is held when under"
  echo "25 % of the mean of its two neighbours; x0-fK = the clean frames predicted after forward K of 4."
  echo; echo "video shift 12:"; awk 'NF == 0 {exit} {print "  " $0}' "$O/ROWS.txt"
  echo; echo "video shift 6 (task 1438, $O6/ROWS.txt):"; awk 'NF == 0 {exit} {print "  " $0}' "$O6/ROWS.txt"
  echo; echo "control: the shift 6 reference measured again in this run (its ref row must equal the one above):"
  awk 'NF == 0 {exit} {print "  " $0}' "$O/ROWS-shift6-control.txt" 2> /dev/null
  echo; cat "$O/first-pass.txt"; } > "$O/BESIDE.tmp.txt" && mv "$O/BESIDE.tmp.txt" "$O/BESIDE.txt" || fail "BESIDE.txt"

# 4. frame sheets of the fur window (frame above, step x8 below): the reference above its twin at the frames where
#    either holds; one more sheet with x0 after each forward on the range with most of the twin's held frames
rm -f "$O"/sheet-*.jpg "$O"/difftile-*.jpg
while read -r a b <&3; do
  run "$PY" -I "$E/sheet1432.py" "$O/sheet-$a-$b.jpg" "shift12|$F/ref.yuv|$a|$b" "shift6|$REF6|$a|$b" "twin|$TWIN|$a|$b" > /dev/null || fail "sheet $a-$b"
done 3< <(cat "$O/RANGES.txt" 2> /dev/null)
if read -r a b < "$O/RANGES.txt.best" 2> /dev/null && [ -n "${b:-}" ] && ls "$F"/x0-f[0-9].yuv > /dev/null 2>&1; then
  specs=(); for k in 1 2 3 4; do [ -s "$F/x0-f$k.yuv" ] && specs+=("x0-f$k|$F/x0-f$k.yuv|$a|$b"); done
  run "$PY" -I "$E/sheet1432.py" "$O/sheet-forwards-$a-$b.jpg" "${specs[@]}" "shift12|$F/ref.yuv|$a|$b" "shift6|$REF6|$a|$b" "twin|$TWIN|$a|$b" > /dev/null \
    || fail "sheet of the forwards"
fi

# 5. the diff video under the colour video (frame n minus frame n-1 per colour channel, x8), each clip and the pair;
#    tiles of the diff half at the sheets' frames, so the diff video can be read as pictures
stack() {  # name, label, yuv
  run /usr/bin/ffmpeg -v error -y -threads 4 -filter_threads 4 "${RAW[@]}" -i "$3" -an -filter_complex "
[0:v]scale=1344:768:flags=lanczos:in_color_matrix=bt601:in_range=tv,format=gbrp,split=3[c][a][b];
[b]tpad=start=1:start_mode=clone[bd];
[a][bd]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8,split=2[d1][d2];
[c]$(dt "$2")[ct];
[d2]$(dt "$2 frame difference x8")[dl];
[ct][dl]vstack=inputs=2:shortest=1[s]" \
    -map "[d1]" "${X264[@]}" "$O/diff-$1.tmp.mp4" -map "[s]" "${X264[@]}" "$O/stack-$1.tmp.mp4" \
    && mv "$O/diff-$1.tmp.mp4" "$O/diff-$1.mp4" && mv "$O/stack-$1.tmp.mp4" "$O/stack-$1.mp4" || fail "diff video of $1"
  while read -r a b <&3; do
    run /usr/bin/ffmpeg -v error -y -i "$O/diff-$1.mp4" -vf "select='between(n\,$a\,$((b - 1)))',scale=320:184,tile=6x2" \
      -vsync 0 -frames:v 1 -update 1 "$O/difftile-$1-$a-$b.jpg" || fail "diff tile $1 $a-$b"
  done 3< <(cat "$O/RANGES.txt" 2> /dev/null)
}
stack ref "authors code video shift 12 float32 host CPU seed 44 $N frames" "$F/ref.yuv"
stack ref6 "authors code video shift 6 float32 host CPU seed 44 $N frames" "$REF6"
stack twin "device twin same request and start noise" "$TWIN"
pair() {  # name, right-hand stack: shift 12 on the left
  run /usr/bin/ffmpeg -v error -y -threads 4 -i "$O/stack-ref.mp4" -i "$O/stack-$2.mp4" -an -filter_complex \
    "[0:v]scale=672:768:flags=lanczos[a];[1:v]scale=672:768:flags=lanczos[b];[a][b]hstack=inputs=2:shortest=1[s]" \
    -map "[s]" "${X264[@]}" "$O/$1.tmp.mp4" && mv "$O/$1.tmp.mp4" "$O/$1.mp4" || fail "$1 video"
}
pair pair-shift6 ref6
pair pair-twin twin

# 5b. one raw x264 export of every clip (veryfast crf 17 mbtree=0, no filter), and the side rows on them: first frames
#     against the start picture (detail and luma at frames 0, 8, 24, 120; bands), sign-text, leaves and fur flicker
for c in "ref12|$F/ref.yuv" "ref6|$REF6" "twin|$TWIN"; do
  n=${c%%|*}; y=${c#*|}
  [ -s "$O/clip-$n.mp4" ] && [ "$O/clip-$n.mp4" -nt "$y" ] && continue
  run /usr/bin/ffmpeg -v error -y -threads 4 "${RAW[@]}" -i "$y" -an "${X264[@]}" "$O/clip-$n.tmp.mp4" \
    && mv "$O/clip-$n.tmp.mp4" "$O/clip-$n.mp4" || fail "export of $n"
done
if [ ! -s "$O/SIDE.txt" ] || [ "$O/clip-ref12.mp4" -nt "$O/SIDE.txt" ]; then
  run "$PY2" -I "$E9/rows1469.py" "$O/SIDE.txt" "$O/side.json" "shift12=$O/clip-ref12.mp4" "shift6=$O/clip-ref6.mp4" \
    "twin=$O/clip-twin.mp4" > "$O/side.log" 2>&1 || fail "side rows: $(tail -n 3 "$O/side.log" | cut -c1-300)"
fi

# 6. the box's own log, record and first-pass rows beside them, and the list of what is here
for f in run.log record.json held-box.jsonl; do [ -s "$F/$f" ] && cp "$F/$f" "$O/box-$f"; done
(cd "$O" && find . -maxdepth 1 -type f ! -name 'FILES.txt*' ! -name '*.tmp.*' -printf '%f\n' | sort | xargs sha256sum > FILES.txt.tmp \
  && mv FILES.txt.tmp FILES.txt) || fail "FILES.txt"
[ $bad = 0 ] && touch "$O/POST-DONE"
say "done, failures: $bad; $(ls "$O" | wc -l) files in $O"
exit $bad
