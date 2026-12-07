#!/bin/bash
# task 1446: the blx04 side of the 124-frame tracking-shot reference (coordinator update of 13:00 PST 12-07): the prompt
# of task 1445's clip (cases.json "mo", sha256-checked), the start noise the device tree draws for seed 44 at 124 frames
# from text alone (no keyframe draw), at 1344x768 and at the half-size early read's 672x384, and the text conditioning
# for each size (the boxes carry no text encoder). Model-free, safe to rerun: each piece done is skipped.
#   ttp detach --step none --cores 8 --mem-gb 200 preptrack -- bash tt-project/t1446/preptrack1446.sh
set -u
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1446; D=/home/smarton/fasth3/data/t1446
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python; CPU=$R/tt-project/harness/bin/fasth3-cpu
TREE=$D/tree-4bf18ea1f153; SHA=4bf18ea1f1538661292cdb6167b1870b8fb50eb4
WANT=30290e69f342cc434efb4abeeed681e959cc7e2fad77a14a326d80d28c7b2d6f
say() { echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p "$D/in"
if [ ! -s "$D/in/mo-prompt.txt" ]; then
  "$PY" -I -c 'import hashlib, json, sys
p = json.load(open(sys.argv[1]))["mo"]["video_prompt"]
h = hashlib.sha256(p.encode()).hexdigest()
if h != sys.argv[3]: sys.exit("prompt sha256 " + h + " is not the one of task 1445")
open(sys.argv[2], "w").write(p)' /home/smarton/fasth3/data/t1445/cases.json "$D/in/mo-prompt.txt.tmp" "$WANT" \
    && mv "$D/in/mo-prompt.txt.tmp" "$D/in/mo-prompt.txt" || { say "the prompt file was not written"; exit 2; }
fi
[ "$(sha256sum < "$D/in/mo-prompt.txt" | cut -d' ' -f1)" = "$WANT" ] || { say "mo-prompt.txt: wrong sha256"; exit 2; }
for v in "track 768 1344" "trackhalf 384 672"; do
  set -- $v; tag=44-124f-$1
  [ -s "$D/noise-s$tag/noise.json" ] || "$CPU" "$PY" -I "$E/noise1446.py" --tree "$TREE" --commit "$SHA" --seed 44 --num-frames 124 \
    --height "$2" --width "$3" --keyframes 0 --out "$D/noise-s$tag" || { say "noise $tag failed"; exit 3; }
  say "noise $tag: $(ls "$D/noise-s$tag" | tr '\n' ' ')"
done
for v in "track 768 1344" "trackhalf 384 672"; do
  set -- $v; tag=44-124f-$1
  [ -e "$D/text-s$tag/TEXT-DONE" ] || FASTH3_CPU_THREAD_CAP=8 "$CPU" "$PY" -I "$E/ref1446.py" flash --text-only --out "$D/text-s$tag" \
    --prompt-file "$D/in/mo-prompt.txt" --weights /home/smarton/fasth3/data/flash/fl2va_bf16 --model /home/smarton/models/minimax-h3 \
    --hyperflow-src "$D/src-gh-flash/repo/src" --seed 44 --height "$2" --width "$3" --num-frames 124 --threads 8 || { say "text state $tag failed"; exit 4; }
  say "text state $tag: sha256 $(sha256sum < "$D/text-s$tag/text-state.pt" | cut -c1-16)"
done
say "PREP-DONE"
