#!/bin/bash
# Task 1436 copy of tt-project/t1420/post1420.sh (its measure scripts are read from t1420): data under t1436, the fasth3-cpu place of
# task 1436, the reference named by REFNAME and given as REFCLIP (encoded on the render box by bfenc1436.sh).
# post1420.sh SEED [NAME=CLIP.mp4 ...]: the inputs of RULE-1420.txt's rows for the seed's CPU reference and for any other
# clip named (a device clip of the same seed and length), all by the same steps. It makes files and judges nothing.
#   1. the reference's one encode from its lossless frames: libx264 veryfast crf 17 mbtree=0 yuv420p 24 fps, no sharpen
#      (always /home/smarton/fasth3/data/t1420/post-s<SEED>/ref-s<SEED>.mp4; made once)
#   2. per clip a frame-difference video (|frame n - frame n-1| per colour channel, x8; frame 0 is black), alone and
#      stacked directly under the colour video
#   3. per clip 2x crops (nearest neighbour) of the head-fur window 100,330,320,240 at frames 8, 24 and 96 beside the
#      start picture's same window
#   4. the measures over all clips of the call: perframe1420.py (BOX=100,330,320,240 MARGIN=16), first1420.py,
#      dark1420.py (copies of /home/smarton/chat-run's with frame 96 in place of 120) and pub1420.py (whole frame)
# Added by task 1436: 3b. 2x crops of the sign window; 4b. bgkept.py and swim.py rows (bgkept.txt, swim.txt);
#   5. a copy of each clip, its crops and its difference videos in PUB/<reference name>/ (PUB: .../private/blur-olderos/ref2)
# Output folder: OUT, else /home/smarton/fasth3/data/t1420/post-s<SEED>. DONE is written there when every step ended well.
# The chain calls it between renders, when the task's fasth3-cpu place is free. By hand while a render holds that place:
# DIRECT=1 (nice 19, 2 threads, no fasth3-cpu: a quick script on our cores).
set -u
SEED=${1:?usage: post1420.sh SEED [NAME=CLIP.mp4 ...]}
shift
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1420
D=/home/smarton/fasth3/data/t1436
R=/home/smarton/fasth3/data/t1124
IMAGE=/home/smarton/fasth3/data/t1185/inputs/ex4-first.png
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf
PY=$R/venv-ref/bin/python
REFDIR=${REFDIR:-$D/ref-s$SEED}  # REFDIR, REFCLIP: another render of the same seed (the exabox one)
REFCLIP=${REFCLIP:-$D/post-s$SEED/ref-s$SEED.mp4}
O=${OUT:-$D/post-s$SEED}
X264=(-c:v libx264 -preset veryfast -crf 17 -x264-params mbtree=0 -pix_fmt yuv420p -r 24)
mkdir -p "$D/post-s$SEED" "$O" "$D/home"

MASK=(TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}")
if [ "${DIRECT:-0}" = 1 ]; then
  TH=2
  RUN=(/usr/bin/nice -n 19)
  THREADS=(OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2)
else
  TH=4
  RUN=("$ROOT/tt-project/harness/bin/fasth3-cpu")
  THREADS=()
fi
run() {
  env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1436 BOX=100,330,320,240 MARGIN=16 \
    "${THREADS[@]}" "${MASK[@]}" "${RUN[@]}" "$@"
}
say() { echo "[$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }
bad=0
fail() { say "FAILED: $*"; bad=1; }
dt() { echo "drawtext=fontfile=$FONT:text='$1':x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6"; }

# 1. the reference's one encode
if [ ! -s "$REFCLIP" ]; then
  [ -f "$REFDIR/DONE" ] || { say "no $REFDIR/DONE: the render of seed $SEED has not ended"; exit 3; }
  n=$(ls "$REFDIR/frames" | grep -c '\.png$')
  say "encoding $n lossless frames of $REFDIR/frames"
  run /usr/bin/ffmpeg -v error -y -threads "$TH" -framerate 24 -i "$REFDIR/frames/%04d.png" -an "${X264[@]}" \
    "$REFCLIP.tmp.mp4" && mv "$REFCLIP.tmp.mp4" "$REFCLIP" || fail "encode of the reference"
fi
[ -s "$REFCLIP" ] || { say "no reference clip"; exit 1; }

NAMES=("${REFNAME:-cpu-s$SEED}")
CLIPS=("$REFCLIP")
for a in "$@"; do
  NAMES+=("${a%%=*}")
  CLIPS+=("${a#*=}")
done

for i in "${!NAMES[@]}"; do
  name=${NAMES[$i]}
  clip=${CLIPS[$i]}
  [ -s "$clip" ] || { fail "no clip $clip"; continue; }
  frames=$(/usr/bin/ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames,width,height \
    -of csv=p=0 "$clip")
  say "$name: $clip (width,height,frames $frames; sha256 $(sha256sum "$clip" | cut -c1-16))"
  # 2. frame-difference video, alone and under the colour video
  if [ ! -s "$O/stack-$name.mp4" ] || [ ! -s "$O/diff-$name.mp4" ]; then
    run /usr/bin/ffmpeg -v error -y -threads "$TH" -filter_threads "$TH" -i "$clip" -an -filter_complex "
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
  # 3. 2x crops of the head-fur window: start picture | frame 8 | frame 24 | frame 96
  if [ ! -s "$O/crops-$name.png" ]; then
    cz="crop=320:240:100:330,scale=640:480:flags=neighbor,format=rgb24,pad=640:508:0:28:black"
    lb() { echo "drawtext=fontfile=$FONT:text='$1':x=6:y=5:fontsize=16:fontcolor=white"; }
    run /usr/bin/ffmpeg -v error -y -threads "$TH" -i "$IMAGE" -i "$clip" -filter_complex "
[0:v]scale=1344:768:flags=lanczos,$cz,$(lb "start picture")[p];
[1:v]scale=1344:768:flags=lanczos,split=3[x][y][z];
[x]select=eq(n\,8),setpts=PTS-STARTPTS,$cz,$(lb "$name frame 8")[c8];
[y]select=eq(n\,24),setpts=PTS-STARTPTS,$cz,$(lb "$name frame 24")[c24];
[z]select=eq(n\,96),setpts=PTS-STARTPTS,$cz,$(lb "$name frame 96")[c96];
[p][c8][c24][c96]hstack=inputs=4" -frames:v 1 "$O/crops-$name.tmp.png" \
      && mv "$O/crops-$name.tmp.png" "$O/crops-$name.png" || fail "crops of $name"
  fi
  # 3b. (task 1436) 2x crops of the sign window 1150,300,192,192 (first1420.py's): start picture | frame 8 | frame 24 | frame 96
  if [ ! -s "$O/crops-sign-$name.png" ]; then
    cs="crop=192:192:1150:300,scale=384:384:flags=neighbor,format=rgb24,pad=384:412:0:28:black"
    ls_() { echo "drawtext=fontfile=$FONT:text='$1':x=4:y=6:fontsize=13:fontcolor=white"; }
    run /usr/bin/ffmpeg -v error -y -threads "$TH" -i "$IMAGE" -i "$clip" -filter_complex "
[0:v]scale=1344:768:flags=lanczos,$cs,$(ls_ "start picture, sign")[p];
[1:v]scale=1344:768:flags=lanczos,split=3[x][y][z];
[x]select=eq(n\,8),setpts=PTS-STARTPTS,$cs,$(ls_ "$name frame 8")[c8];
[y]select=eq(n\,24),setpts=PTS-STARTPTS,$cs,$(ls_ "$name frame 24")[c24];
[z]select=eq(n\,96),setpts=PTS-STARTPTS,$cs,$(ls_ "$name frame 96")[c96];
[p][c8][c24][c96]hstack=inputs=4" -frames:v 1 "$O/crops-sign-$name.tmp.png" \
      && mv "$O/crops-sign-$name.tmp.png" "$O/crops-sign-$name.png" || fail "sign crops of $name"
  fi
done

# 4. the measures (python -I; the clips are only decoded by ffmpeg)
run "$PY" -I "$T/perframe1420.py" "$IMAGE" "${CLIPS[@]}" > "$O/perframe.tmp" 2> "$O/perframe.err" \
  && mv "$O/perframe.tmp" "$O/perframe.txt" || fail "perframe1420.py (see $O/perframe.err)"
run "$PY" -I "$T/first1420.py" "${CLIPS[@]}" > "$O/first.tmp" 2> "$O/first.err" \
  && mv "$O/first.tmp" "$O/first.txt" || fail "first1420.py (see $O/first.err)"
run "$PY" -I "$T/dark1420.py" "$IMAGE" "${CLIPS[@]}" > "$O/dark.tmp" 2> "$O/dark.err" \
  && mv "$O/dark.tmp" "$O/dark.txt" || fail "dark1420.py (see $O/dark.err)"
run "$PY" -I "$T/pub1420.py" "$O/pub.tmp.json" "${CLIPS[@]}" > "$O/pub.tmp" 2> "$O/pub.err" \
  && mv "$O/pub.tmp.json" "$O/pub.json" && mv "$O/pub.tmp" "$O/pub.txt" || fail "pub1420.py (see $O/pub.err)"
# 4b. (task 1436) the background rows: /home/smarton/chat-run's bgkept.py (kept_min) and swim.py (cam_px_s), read-only, one JSON line a clip
CHAT=/home/smarton/chat-run
for tool in bgkept swim; do
  : > "$O/$tool.tmp"
  for i in "${!NAMES[@]}"; do
    r=$(run "$PY" -I "$CHAT/$tool.py" "${CLIPS[$i]}" < /dev/null 2>> "$O/$tool.err" | tail -1)
    case "$r" in \{*) echo "${NAMES[$i]} $r" >> "$O/$tool.tmp" ;; *) fail "$tool.py on ${NAMES[$i]} (see $O/$tool.err)" ;; esac
  done
  mv "$O/$tool.tmp" "$O/$tool.txt"
done

# 5. (task 1436) the clips, crops and difference videos for the chat: PUB/<reference name>/
PUB=${PUB:-/home/smarton/fasth3/private/blur-olderos/ref2}
P=$PUB/${NAMES[0]}
mkdir -p "$P" && for i in "${!NAMES[@]}"; do
  n=${NAMES[$i]}
  cp -f "${CLIPS[$i]}" "$P/$n.mp4" && cp -f "$O/crops-$n.png" "$O/crops-sign-$n.png" "$O/stack-$n.mp4" "$O/diff-$n.mp4" "$P/" || fail "copy of $n to $P"
done

{
  echo "post1420.sh seed $SEED, $(TZ=America/Los_Angeles date +'%Y-%m-%d %H:%M PST'), blx04, $(/usr/bin/ffmpeg -version | head -1 | cut -c1-40)"
  echo "export: libx264 veryfast crf 17 mbtree=0 yuv420p 24 fps, no sharpen (reference: from the lossless frames)"
  for i in "${!NAMES[@]}"; do echo "${NAMES[$i]} ${CLIPS[$i]} sha256 $(sha256sum "${CLIPS[$i]}" 2>/dev/null | cut -d' ' -f1)"; done
} > "$O/FILES.txt"
cp -f "$O/FILES.txt" "$P/FILES.txt" 2> /dev/null
if [ "$bad" = 0 ]; then
  date -u +"%F %T UTC" > "$O/DONE"
  say "done: $O"
else
  say "ended with failures: $O"
  exit 1
fi
