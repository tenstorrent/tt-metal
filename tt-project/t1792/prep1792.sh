#!/bin/bash
# prep1792.sh: on the project host, what the two authors' CPU renders of task 1792 need and the boxes cannot make
# (they carry no text encoder): the inputs with their sha256, the start noise of seed 42 from the device tree's own
# call (tree files read at ltx-rt 46dfa072d6a5), and the text state of each case from the authors' conditioner.
# Cases: text (cafe, st1) and fl (first + last: hedgehog pictures, the plain ex4 prompt). 107 frames, 1344x768.
# Launch: ttp detach --step none --cores 8 --mem-gb 200 prep1792 -- bash tt-project/t1792/prep1792.sh
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1446; F=$R/tt-project/t1517; X=$R/tt-project/t1792
D=/home/smarton/fasth3/data/flash-authors-ref
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python; CPU=$R/tt-project/harness/bin/fasth3-cpu
SHA=46dfa072d6a5b8c6521fc04c147d21977cb9365d; TREE=$D/tree-46dfa072d6a5
A=/home/smarton/fasth3/data/exabox/stage-b03u08-1210T085607   # the same two files the device lane holds in in/frames
say() { echo "[prep1792 $(date '+%F %T %Z')] $*"; }
mkdir -p "$D/in" "$TREE/h3tree"

# inputs
cp "$X/in/st1-prompt.txt" "$X/in/ex4-prompt.txt" "$D/in/"
cp "$A/ex4-first.png" "$D/in/first.png"; cp "$A/ex4-last.png" "$D/in/last.png"
(cd "$D/in" && sha256sum -c --quiet - <<'EOF'
558b0278a1c39cfe36faa095ed4176256e3c3be66dd81e8097db020dcfebdc86  st1-prompt.txt
f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085  ex4-prompt.txt
fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9  first.png
b7ceefb82f790081cc00572c36b60cd274b034db8b5a6bef3ae2a62183aa927e  last.png
EOF
)
say "inputs match their sha256"

# the device tree's noise files, read from git at the served commit
if [ ! -s "$TREE/SHA256SUMS" ]; then
  : > "$TREE/h3tree/__init__.py"
  for f in packing.py conditioning.py; do
    git -C "$R" show "$SHA:models/tt_dit/pipelines/minimax_h3/$f" > "$TREE/h3tree/$f"
  done
  git -C "$R" show "$SHA:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py" > "$TREE/pipeline_minimax_h3.py"
  (cd "$TREE" && sha256sum h3tree/__init__.py h3tree/packing.py h3tree/conditioning.py pipeline_minimax_h3.py > SHA256SUMS)
fi
say "tree files at $SHA: $(wc -l < "$TREE/SHA256SUMS") files"

# start noise: text has no keyframe, first + last has two
for c in text:0 fl:2; do
  n=${c%%:*}; k=${c##*:}
  [ -s "$D/noise-$n-s42/noise.json" ] || "$CPU" "$PY" -I "$E/noise1446.py" --tree "$TREE" --commit "$SHA" --seed 42 \
    --num-frames 107 --height 768 --width 1344 --keyframes "$k" --out "$D/noise-$n-s42"
  say "noise $n: $(ls "$D/noise-$n-s42" | tr '\n' ' ')"
done

# text states (the authors' conditioner; the transformer is not loaded)
COMMON=(--weights /home/smarton/fasth3/data/flash/fl2va_bf16 --model /home/smarton/models/minimax-h3
  --hyperflow-src /home/smarton/fasth3/data/t1446/src-gh-flash/repo/src --seed 42 --height 768 --width 1344
  --num-frames 107 --lift-min-duration --threads 8)
[ -e "$D/text-text-s42/TEXT-DONE" ] || FASTH3_CPU_THREAD_CAP=8 "$CPU" "$PY" -I "$F/ref1517.py" flash --text-only \
  --out "$D/text-text-s42" --prompt-file "$D/in/st1-prompt.txt" "${COMMON[@]}"
say "text state text: $(ls "$D/text-text-s42" | tr '\n' ' ')"
[ -e "$D/text-fl-s42/TEXT-DONE" ] || FASTH3_CPU_THREAD_CAP=8 "$CPU" "$PY" -I "$F/ref1517.py" flash --text-only \
  --out "$D/text-fl-s42" --prompt-file "$D/in/ex4-prompt.txt" --image "$D/in/first.png" --last-image "$D/in/last.png" \
  "${COMMON[@]}"
say "text state fl: $(ls "$D/text-fl-s42" | tr '\n' ' ')"
say "PREP-DONE"
