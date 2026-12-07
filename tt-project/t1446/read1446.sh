#!/bin/bash
# task 1446: one seed's read of the HyperFlow Flash CPU reference and, when it is there, the device twin of arm A
# (the author's branch): run facts, the export check, the rule's rows, the first pass (PSNR and PCC) beside the
# 8-step HyperFlow's same row from task 1420, the sheets for the look, background, sound and the VBench lines found.
# Read-only on its inputs; writes sheets and small result files under /home/smarton/fasth3/data/t1446.
#   read1446.sh SEED BOX [POSTDIR]        (post1446.sh must have ended for that seed: POSTDIR/DONE)
set -u
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project; E=$T/t1446; D=/home/smarton/fasth3/data/t1446
S=${1:?seed}; BOX=${2:?box}; P=${3:-$D/post-$BOX-s$S}; REF=$D/ref-$BOX-s$S
CPU=$T/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python; CHAT=/home/smarton/chat-run
RC=$P/ref-s$S.mp4; TW=$D/twins/hfa-ex4s-n107-f6-a-s$S-raw.mp4
Y=$(ls /home/smarton/fasth3/data/t1445/out/*/frames/flashA-ex4s-n107-f6-a-s$S.yuv 2>/dev/null | head -n 1)
AUD=$(ls /home/smarton/fasth3/data/t1445/out/*/frames/flashA-ex4s-n107-f6-a-s$S.audio.npy 2>/dev/null | head -n 1)
cd "$R" || exit 1
[ -f "$P/DONE" ] || { echo "no $P/DONE: post1446.sh has not ended for seed $S"; exit 3; }
clips=("$RC"); names=("ref-s$S"); [ -f "$TW" ] && { clips+=("$TW"); names+=("hfa-s$S"); }
mkdir -p "$D/pass" "$D/bg" "$D/look-s$S" "$D/more-s$S"

echo "== s$S: the reference's run ($BOX; $(head -c 80 "$REF/node" 2>/dev/null | tr '\n' ' ')) =="
echo "frames $(ls "$REF/frames" 2>/dev/null | wc -l); final-latents.pt sha256 $(sha256sum "$REF/final-latents.pt" 2>/dev/null | cut -c1-16); twin clip: $([ -f "$TW" ] && echo "$TW" || echo none yet); twin yuv: ${Y:-none}; noise check: $(head -c 300 "$D/noise-s$S.cmp" 2>/dev/null || echo 'no twin record yet')"
grep -n -iE 'threads, prompt|noise (condition|video|audio):|read back|replay|kept|forward [0-9]+: [0-9.]+ min|final video latents|decoded in|pipeline call done|lossless frames' "$REF/run.log" 2>/dev/null \
  | sed -E 's/; memory .*//; s/; x \(.*//' | cut -c1-250 | head -n 30

echo "== s$S: export (one line for every clip compared; read from each file) =="
cut -c1-200 "$P/FILES.txt" 2>/dev/null
for c in "${clips[@]}"; do
  echo "$(basename "$c"): $(/usr/bin/ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,pix_fmt,has_b_frames,nb_frames,bit_rate -of csv=p=0 "$c" 2>&1 | head -c 120) | $(head -c 4000000 "$c" | strings -n 20 | grep -m 1 'x264 - core' | grep -o -E 'core [0-9]+|crf=[0-9.]+|mbtree=[0-9]|bframes=[0-9]+|rc=[a-z]+|subme=[0-9]+|me=[a-z]+|ref=[0-9]+|trellis=[0-9]' | tr '\n' ' ')"
done

echo "== s$S: rows (rule: P1 D min >= 0.95x ref; P2 FF, ST, LV each <= 1.05x ref; P3 luma within 2.0) =="
python3 -I "$T/t1420/rows1420.py" "$P" 2>&1 | cut -c1-330 | head -n 14

echo "== s$S: first pass (shown beside, decides nothing) =="
if [ -f "$TW" ]; then
  "$CPU" "$PY" -I "$E/pass1446.py" "$D/pass/s$S-mp4.json" "$RC" "flash6-A=$TW" 2>&1 | tail -n 3 | cut -c1-300
  if [ -n "$Y" ]; then
    "$CPU" "$PY" -I "$E/pass1446.py" "$D/pass/s$S-yuv.json" "$REF/frames" "flash6-A=$Y" 2>&1 | tail -n 3 | cut -c1-300
    "$CPU" "$PY" -I "$T/t1420/more1420.py" "$D/more-s$S/more.json" "$REF/frames" "hfa=$Y" 2>&1 | tail -n 6 | cut -c1-300
  fi
else
  echo "no twin yet: the pair rows wait on task 1445's 4 s clips"
fi
C8=$D/pass/s$S-8step.txt  # context: task 1420's 8-step HyperFlow reference against its arm A twin, the same measure
if [ ! -s "$C8" ]; then
  r8=$(ls /home/smarton/fasth3/data/t1420/post-yyz2-*-s$S/ref-s$S.mp4 2>/dev/null | head -n 1); t8=/home/smarton/fasth3/data/t1419/post/clips/hfa-ex4s-n107-f8-a-s$S-raw.mp4
  [ -n "$r8" ] && [ -f "$t8" ] && "$CPU" "$PY" -I "$E/pass1446.py" "$D/pass/s$S-8step.json" "$r8" "hyperflow8-A=$t8" 2>&1 | tail -n 2 | cut -c1-300 > "$C8.tmp" && mv "$C8.tmp" "$C8"
fi
echo "context, task 1420 (8-step HyperFlow, same request and seed): $(head -c 400 "$C8" 2>/dev/null || echo 'not computed')"

echo "== s$S: sheets for the look =="
L=$D/look-s$S; in=(); n=0
for name in "${names[@]}"; do
  [ -f "$P/crops-$name.png" ] && { in+=(-i "$P/crops-$name.png"); n=$((n + 1)); }
  [ -f "$P/stack-$name.mp4" ] && /usr/bin/ffmpeg -v error -y -i "$P/stack-$name.mp4" -vf "select='eq(n,30)+eq(n,60)+eq(n,96)',scale=448:-2,tile=3x1" -vsync 0 -frames:v 1 "$L/stack-$name.png" < /dev/null
done
if [ $n -ge 2 ]; then /usr/bin/ffmpeg -v error -y "${in[@]}" -filter_complex "vstack=inputs=$n" "$L/crops-sheet-s$S.png" < /dev/null
elif [ $n = 1 ]; then cp "${in[1]}" "$L/crops-sheet-s$S.png"; fi
echo "crops (start picture | frame 8 | 24 | 96; rows: ${names[*]}): $L/crops-sheet-s$S.png"
echo "colour over difference x8 at frames 30, 60, 96: $(ls "$L"/stack-*.png 2>/dev/null | tr '\n' ' ')"
echo "videos: $(ls "$P"/stack-*.mp4 "$P"/diff-*.mp4 2>/dev/null | tr '\n' ' ')"

echo "== s$S: background =="
for c in "${clips[@]}"; do echo "bgkept $(basename "$c"): $("$CPU" "$PY" -I "$CHAT/bgkept.py" "$c" 2>&1 | tail -n 1 | cut -c1-300)"; done
if [ -f "$TW" ]; then
  echo "s$S-flash6-A $RC $TW" > "$D/bg/pairs-s$S.txt"
  "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$D/bg/pairs-s$S.txt" --out "$D/bg/rows-s$S.jsonl" --viz "$D/bg/viz-s$S" > "$D/bg/bgstab-s$S.log" 2>&1
  python3 "$T/t1429/bgrows.py" "$D/bg/rows-s$S.jsonl" 2>&1 | cut -c1-330 | head -n 6
fi

echo "== s$S: sound (no pass line) =="
a=("ref=$REF/authors-export.mp4"); [ -n "$AUD" ] && a+=("flash6-A=$AUD")
"$CPU" "$PY" -I "$E/audio1446.py" "${a[@]}" 2>&1 | tail -n 3 | cut -c1-300

echo "== s$S: VBench lines found (aesthetic_quality is not scored: the project's tool has no model for it) =="
grep -h '^VB ' "$D"/vb/*-s$S-*.log 2>/dev/null | cut -c1-300
exit 0
