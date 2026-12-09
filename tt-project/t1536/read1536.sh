#!/bin/bash
# task 1536: the read of the bf16 CPU clip, after tt-project/t1446/post1446.sh (without its box-free note). The measure
# scripts are read unchanged from tt-project/t1420, t1446 and t1553. It makes files and judges nothing.
#   read1536.sh [NAME]     NAME: the clip's short name (default bf16)
#   env F: the clip's folder (frames/%04d.png and DONE; default the fetched bf16 clip), OUT: where the files go
#   0. sha256 of RULE.txt, before the clip is opened
#   1. the clip's one encode from its lossless frames (task 1419's line) and its raw I420 (the same ffmpeg conversion
#      bgshift1446.py makes of the reference's frames)
#   2. task 1553's checker first (the update of 20:20 EST 12-08): step1553.py on the lossless frames of NAME and of
#      device arm O, fold1553.py on the mp4 of both
#   3. bgshift1446.py: float32 reference (ref) | NAME | device arm O, then rule1536.py (RULE.txt's three conditions)
#   4. per clip the frame-difference video (x8) under the colour video and the 2x head-fur crops (frames 8, 24, 96)
#   5. perframe1420.py, first1420.py, dark1420.py, pub1420.py over float32 reference, NAME, device arm O
#   6. the pair NAME left, device arm O right, labelled, 1280 px wide
# Every step runs through fasth3-cpu (one process at a time, at most 4 threads). A file that exists is not made again.
set -u
NAME=${1:-bf16}
ROOT=/home/smarton/fasth3/tt-metal
P=$ROOT/tt-project
D=/home/smarton/fasth3/data/t1536
F=${F:-$D/ref-bf16-s42}
O=${OUT:-$D/read}
REF=/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42               # float32, the authors' code (task 1446)
REFCLIP=/home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s42/ref-s42.mp4
DEV=/home/smarton/fasth3/data/t1517/out/flasho1517                    # device arm O, blx04 job 141 (task 1517)
C=flashO-ex4s-n107-f6-a-s42
IMAGE=/home/smarton/fasth3/data/t1185/inputs/ex4-first.png
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
PYCV=$ROOT/python_env/bin/python                                      # has OpenCV, which step1553.py needs
LEFT=${LEFT:-code of the authors on CPU, bf16, yyz2-c31u02, 2026-12-08, repo dc67ea77de77}
RIGHT=${RIGHT:-our device, arm O, blx04 job 141, 2026-12-08, tree 10155687b2b4}
X264=(-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24)  # task 1419's line, word for word
mkdir -p "$O" "$D/home"
run() {
  env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1536 BOX=100,330,320,240 MARGIN=16 \
    TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}" \
    "$P/harness/bin/fasth3-cpu" "$@"
}
say() { echo "[$(TZ=America/Toronto date +'%m-%d %H:%M:%S EST')] $*"; }
bad=0
fail() { say "FAILED: $*"; bad=1; }
dt() { echo "drawtext=fontfile=$FONT:text='$1':x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6"; }

# 0. the rule as it was written before the clip existed
(cd "$P/t1536" && sha256sum -c RULE.txt.sha256) || { say "RULE.txt changed: stop"; exit 2; }
[ -f "$F/DONE" ] || { say "no $F/DONE: the render has not ended"; exit 3; }
n=$(ls "$F/frames" | grep -c '\.png$')
[ "$n" = 107 ] || { say "$n frames in $F/frames, not 107"; exit 3; }
for f in "$REF/frames/0000.png" "$REFCLIP" "$DEV/$C.mp4" "$DEV/frames/$C.yuv"; do [ -s "$f" ] || { say "missing $f"; exit 3; }; done

# 1. one encode and raw I420
CLIP=$O/$NAME-s42.mp4
YUV=$O/$NAME-s42.yuv
[ -s "$CLIP" ] || { run /usr/bin/ffmpeg -v error -y -threads 4 -framerate 24 -i "$F/frames/%04d.png" -an "${X264[@]}" \
  "$CLIP.tmp.mp4" && mv "$CLIP.tmp.mp4" "$CLIP" || fail "encode of $NAME"; }
[ -s "$YUV" ] || { run /usr/bin/ffmpeg -v error -y -framerate 24 -i "$F/frames/%04d.png" -f rawvideo -pix_fmt yuv420p \
  "$YUV.tmp" && mv "$YUV.tmp" "$YUV" || fail "raw I420 of $NAME"; }
[ -s "$CLIP" ] && [ -s "$YUV" ] || { say "no clip of $NAME"; exit 1; }

# 2. task 1553's checker
[ -s "$O/step1553.txt" ] || { run "$PYCV" -I "$P/t1553/step1553.py" "$O/step1553.json" "$NAME=$YUV" "O=$DEV/frames/$C.yuv" \
  > "$O/step1553.tmp" 2> "$O/step1553.err" && mv "$O/step1553.tmp" "$O/step1553.txt" || fail "step1553.py (see $O/step1553.err)"; }
[ -s "$O/fold1553.txt" ] || { run "$PYCV" -I "$P/t1553/fold1553.py" "$O/fold1553.json" "$NAME=$CLIP" "O=$DEV/$C.mp4" \
  > "$O/fold1553.tmp" 2> "$O/fold1553.err" && mv "$O/fold1553.tmp" "$O/fold1553.txt" || fail "fold1553.py (see $O/fold1553.err)"; }

# 3. the background's shift and RULE.txt's three conditions
[ -s "$O/bgshift.txt" ] || { run "$PY" -I "$P/t1446/bgshift1446.py" "$O/bgshift.json" "$REF/frames" "$NAME=$YUV" "O=$DEV/frames/$C.yuv" \
  > "$O/bgshift.tmp" 2> "$O/bgshift.err" && mv "$O/bgshift.tmp" "$O/bgshift.txt" || fail "bgshift1446.py (see $O/bgshift.err)"; }
[ -s "$O/bgshift.json" ] && { run "$PY" -I "$P/t1536/rule1536.py" "$O/bgshift.json" > "$O/rule.tmp" 2> "$O/rule.err" \
  && mv "$O/rule.tmp" "$O/rule.txt" || fail "rule1536.py (see $O/rule.err)"; }

# 4. difference videos and crops
NAMES=("float32" "$NAME" "O")
CLIPS=("$REFCLIP" "$CLIP" "$DEV/$C.mp4")
for i in 0 1 2; do
  name=${NAMES[$i]}
  clip=${CLIPS[$i]}
  say "$name: $clip ($(/usr/bin/ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames,width,height -of csv=p=0 "$clip"); sha256 $(sha256sum "$clip" | cut -c1-16))"
  if [ ! -s "$O/stack-$name.mp4" ] || [ ! -s "$O/diff-$name.mp4" ]; then
    run /usr/bin/ffmpeg -v error -y -threads 4 -filter_threads 4 -i "$clip" -an -filter_complex "
[0:v]scale=1344:768:flags=lanczos,format=gbrp,split=3[c][a][b];
[b]tpad=start=1:start_mode=clone[bd];
[a][bd]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8,split=2[d1][d2];
[c]$(dt "$name")[ct];
[d2]$(dt "$name frame difference x8")[dl];
[ct][dl]vstack=inputs=2:shortest=1[s]" \
      -map "[d1]" "${X264[@]}" "$O/diff-$name.tmp.mp4" -map "[s]" "${X264[@]}" "$O/stack-$name.tmp.mp4" \
      && mv "$O/diff-$name.tmp.mp4" "$O/diff-$name.mp4" && mv "$O/stack-$name.tmp.mp4" "$O/stack-$name.mp4" \
      || fail "difference video of $name"
  fi
  if [ ! -s "$O/crops-$name.png" ]; then
    cz="crop=320:240:100:330,scale=640:480:flags=neighbor,format=rgb24,pad=640:508:0:28:black"
    lb() { echo "drawtext=fontfile=$FONT:text='$1':x=6:y=5:fontsize=16:fontcolor=white"; }
    run /usr/bin/ffmpeg -v error -y -threads 4 -i "$IMAGE" -i "$clip" -filter_complex "
[0:v]scale=1344:768:flags=lanczos,$cz,$(lb "start picture")[p];
[1:v]scale=1344:768:flags=lanczos,split=3[x][y][z];
[x]select=eq(n\,8),setpts=PTS-STARTPTS,$cz,$(lb "$name frame 8")[c8];
[y]select=eq(n\,24),setpts=PTS-STARTPTS,$cz,$(lb "$name frame 24")[c24];
[z]select=eq(n\,96),setpts=PTS-STARTPTS,$cz,$(lb "$name frame 96")[c96];
[p][c8][c24][c96]hstack=inputs=4" -frames:v 1 "$O/crops-$name.tmp.png" \
      && mv "$O/crops-$name.tmp.png" "$O/crops-$name.png" || fail "crops of $name"
  fi
done

# 5. the measures (python -I; the clips are only decoded by ffmpeg)
T=$P/t1420
[ -s "$O/perframe.txt" ] || { run "$PY" -I "$T/perframe1420.py" "$IMAGE" "${CLIPS[@]}" > "$O/perframe.tmp" 2> "$O/perframe.err" \
  && mv "$O/perframe.tmp" "$O/perframe.txt" || fail "perframe1420.py (see $O/perframe.err)"; }
[ -s "$O/first.txt" ] || { run "$PY" -I "$T/first1420.py" "${CLIPS[@]}" > "$O/first.tmp" 2> "$O/first.err" \
  && mv "$O/first.tmp" "$O/first.txt" || fail "first1420.py (see $O/first.err)"; }
[ -s "$O/dark.txt" ] || { run "$PY" -I "$T/dark1420.py" "$IMAGE" "${CLIPS[@]}" > "$O/dark.tmp" 2> "$O/dark.err" \
  && mv "$O/dark.tmp" "$O/dark.txt" || fail "dark1420.py (see $O/dark.err)"; }
[ -s "$O/pub.txt" ] || { run "$PY" -I "$T/pub1420.py" "$O/pub.tmp.json" "${CLIPS[@]}" > "$O/pub.tmp" 2> "$O/pub.err" \
  && mv "$O/pub.tmp.json" "$O/pub.json" && mv "$O/pub.tmp" "$O/pub.txt" || fail "pub1420.py (see $O/pub.err)"; }

# 6. the pair: NAME left, device arm O right
PAIR=$O/pair-$NAME-left-device-O-right.mp4
[ -s "$PAIR" ] || { run /usr/bin/ffmpeg -v error -y -threads 4 -i "$CLIP" -i "$DEV/$C.mp4" -an -filter_complex "
[0:v]scale=640:366:flags=lanczos,pad=640:400:0:34:black,drawtext=fontfile=$FONT:text='$LEFT':x=6:y=4:fontsize=11:fontcolor=white,drawtext=fontfile=$FONT:text='LEFT':x=6:y=18:fontsize=12:fontcolor=white[l];
[1:v]scale=640:366:flags=lanczos,pad=640:400:0:34:black,drawtext=fontfile=$FONT:text='$RIGHT':x=6:y=4:fontsize=11:fontcolor=white,drawtext=fontfile=$FONT:text='RIGHT':x=6:y=18:fontsize=12:fontcolor=white[r];
[l][r]hstack=inputs=2:shortest=1" "${X264[@]}" "$PAIR.tmp.mp4" && mv "$PAIR.tmp.mp4" "$PAIR" || fail "pair"; }

{
  echo "read1536.sh $NAME, $(TZ=America/Toronto date +'%Y-%m-%d %H:%M EST'), blx04, $(/usr/bin/ffmpeg -version | head -1 | cut -c1-40)"
  echo "export: libx264 veryfast crf 17 bframes=0 mbtree=0 yuv420p 24 fps tagged bt709/smpte170m/tv, no sharpen: task 1419's line ($NAME and float32: from the lossless frames; O: the pipeline's own export)"
  echo "$NAME frames: $F/frames"
  for i in 0 1 2; do echo "${NAMES[$i]} ${CLIPS[$i]} sha256 $(sha256sum "${CLIPS[$i]}" 2>/dev/null | cut -d' ' -f1)"; done
} > "$O/FILES.txt"
if [ "$bad" = 0 ]; then
  date -u +"%F %T UTC" > "$O/DONE"
  say "done: $O"
else
  say "ended with failures: $O"
  exit 1
fi
