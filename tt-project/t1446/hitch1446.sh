#!/bin/bash
# task 1446: the post step of a 124-frame tracking-shot reference (watch1446.sh calls it as POST once the frames are on
# blx04): one export line for the reference and, where its lossless frames exist, for task 1445's device clip; a video of
# the frame-to-frame difference (x8) under each colour video; the frame-step rows (hitch1446.py) posted as
# `ROWS flash-cpu hitch`; then the lossless frames on the box are deleted and Quad is told that the render has ended.
#   REFDIR=<fetched folder with frames/> REFCLIP=<export to write> OUT=<.../post-<alias>-s<TAG>> hitch1446.sh TAG
set -u
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1446; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1446
TAG=${1:?tag}; : "${REFDIR:?}" "${REFCLIP:?}" "${OUT:?}"
T=/mnt/raid/smarton/fasth3-ref1446; b=${OUT##*/post-}; A=${b%-s$TAG}
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python; TW=/home/smarton/fasth3/data/t1445/out
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"; TH=2; RUN=(/usr/bin/nice -n 19)
X264=(-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24)
pst() { TZ=America/Los_Angeles date +"%H:%M PST %m-%d"; }
case $TAG in
  44-124f-track) SIZE=1344x768; RT="124f track"; NLL= ;;
  44-124f-trackhalf) SIZE=672x384; RT="124f track half"; NLL=" Early read at about half size: not like for like with the device clip." ;;
  *) echo "hitch1446: unknown tag $TAG"; exit 2 ;;
esac
mkdir -p "$OUT"; cd "$OUT" || exit 1
n=$(ls "$REFDIR/frames" 2> /dev/null | grep -c '\.png$')
if [ "$n" != 124 ]; then
  echo "hitch1446: $n frames in $REFDIR/frames, 124 expected"
  "$TTP" note "t1446: the $RT reference on $A ended with $n lossless frames on blx04 where 124 are expected ($REFDIR/frames) at $(pst): no rows written, nothing deleted on the box. The next run of task 1446 reads it." > /dev/null 2>&1
  exit 1
fi
"${RUN[@]}" /usr/bin/ffmpeg -v error -y -threads $TH -framerate 24 -i "$REFDIR/frames/%04d.png" -an "${X264[@]}" "$REFCLIP" || { echo "hitch1446: the export of the reference failed"; exit 1; }
CL=("cpu-${RT// /-}=$REFCLIP"); how="the reference from its lossless frames"
y=$TW/flasha4/frames/flashA-mos-n124-f6-t-s44.yuv; m=$TW/flasha4/flashA-mos-n124-f6-t-s44.mp4
if [ -s "$y" ] && [ "$(stat -c %s "$y")" = $((1344 * 768 * 3 / 2 * 124)) ] &&
   "${RUN[@]}" /usr/bin/ffmpeg -v error -y -threads $TH -f rawvideo -pix_fmt yuv420p -s 1344x768 -framerate 24 -i "$y" -an "${X264[@]}" "$OUT/dev-124f.mp4"; then
  CL+=("dev-124f=$OUT/dev-124f.mp4"); how="$how; task 1445's 124-frame device clip from its lossless frames by the same export line"
elif [ -s "$m" ]; then
  CL+=("dev-124f-mp4=$m"); how="$how; task 1445's 124-frame device clip as its own mp4 (its lossless frames were not found)"
else
  how="$how; task 1445's 124-frame device clip is not there yet"
fi
x=$(ls "$TW"/flasha1/*mos-n243-f6-t-s44.mp4 2> /dev/null | head -n 1)
[ -n "$x" ] && { CL+=("dev-243f-mp4=$x"); how="$how; the 243-frame device clip as its own mp4 (context)"; }
for c in "${CL[@]}"; do
  nm=${c%%=*}; f=${c#*=}
  "${RUN[@]}" /usr/bin/ffmpeg -v error -y -threads $TH -filter_threads $TH -i "$f" -an -filter_complex "[0:v]format=gbrp,split=3[c][a][b];[b]tpad=start=1:start_mode=clone[bd];[a][bd]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8[d];[c][d]vstack=inputs=2:shortest=1[s]" -map "[s]" "${X264[@]}" "$OUT/stack-$nm.mp4" || echo "hitch1446: no difference video for $nm"
done
if ! "${RUN[@]}" "$PY" -I "$E/hitch1446.py" "$OUT/rows.json" "${CL[@]}" > "$OUT/rows.txt" 2> "$OUT/rows.err"; then
  err=$(tail -n 3 "$OUT/rows.err" | tr '\n' '|' | cut -c1-300); echo "hitch1446: the measure failed: $err"
  "$TTP" note "t1446: the frame-step measure of the $RT reference failed at $(pst): $err. Clips and frames are kept ($OUT, $REFDIR); nothing deleted on $A." > /dev/null 2>&1
  exit 1
fi
cmp=$(python3 -I "$E/noisecmp1446.py" "$TAG" 2>&1 | head -c 300)
body=$(grep '^NOTE ' "$OUT/rows.txt" | cut -c6- | cut -c1-300 | tr '\n' ' ' | cut -c1-760)
"$TTP" note "ROWS flash-cpu hitch ($RT; authors' code on host CPU $A, float32, 124 frames $SIZE, seed 44, 6 forwards, tracking shot from text): frame step over the clip's median at frames 52, 60, 76, 84, 108 (in brackets) beside two neighbours each side. Task 1445's 124-frame device clip jumps at 60, 84 and 108 (1.50 1.44 1.38) and not at 52 and 76; its hitch limit is 1.61.$NLL $body" > /dev/null 2>&1
del=$(timeout 120 $SSH "$A" "rm -rf $T/ref-s$TAG/frames && echo deleted; du -sh $T | cut -f1" < /dev/null 2>&1 | tr '\n' ' ' | head -c 80)
"$TTP" note "ROWS flash-cpu hitch ($RT) files: exports: $(echo "$how" | cut -c1-330). Difference video under the colour video: $OUT/stack-<name>.mp4. Table: $OUT/rows.txt (rows.json has every frame). Start noise beside task 1445's record: $(echo "$cmp" | cut -c1-160). Lossless frames: kept on blx04 in $REFDIR/frames; on $A: $del (du -sh of $T after it). The read of these rows follows in task 1446's next run." > /dev/null 2>&1
"$TTP" note --to Quad "FYI, no action needed: FastH3 task 1446's host-CPU render on $A (HyperFlow Flash reference, 124 frames $SIZE) ended at $(pst) and its frames are on blx04. Nothing of that render runs on $A now; its files stay under $T until the rows are checked, then the folder is removed. [Authored by AI]" > /dev/null 2>&1
"$TTP" note "ROWS flash-cpu box free $A: the $RT render has ended and its clip is on blx04 ($REFCLIP) at $(pst); no render of task 1446 runs on $A now. Folder $T stays until the rows are checked." > /dev/null 2>&1
"$TTP" progress report result --key "flash-hitch-$TAG" "$A: frame-step rows of the $RT reference written at $(pst): $OUT/rows.txt" > /dev/null 2>&1
"$TTP" obligation progress o569 "ROWS flash-cpu hitch ($RT) posted at $(pst): $OUT/rows.txt" --task 1446 > /dev/null 2>&1
touch "$OUT/DONE"
