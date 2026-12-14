#!/bin/bash
# prep1870.sh: on the project host, what the constructed CPU reference of task 1870 needs before the text state:
# the inputs with their sha256, and the start noise of seed 42 from the device tree's own call (tree files read
# with `git show` at the commit the device job runs; the root's HEAD is not moved). No model is loaded; the noise
# draw takes seconds (through fasth3-cpu). From tt-project/t1792/prep1792.sh.
# Environment: D1870 (the work folder), SHA (the ltx-rt commit of the device job), FIRST / LAST (the two pictures,
# 1344x768), VOICE. Defaults: the two pictures of the device job (arm v6: data/t1543/lxr-rfl/anchor-first.png and
# anchor-last.png), task 1841's voice, the ex4 prompt.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1870
D=${D1870:-/home/smarton/fasth3/data/flash-fl-voice-cpu-ref}
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python; CPU=$R/tt-project/harness/bin/fasth3-cpu
SHA=${SHA:-bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae}; TREE=$D/tree-${SHA:0:12}
FIRST=${FIRST:-/home/smarton/fasth3/data/t1543/lxr-rfl/anchor-first.png}   # the device job's first picture (arm v6: ddf36130...)
LAST=${LAST:-/home/smarton/fasth3/data/t1543/lxr-rfl/anchor-last.png}      # the device job's last picture (arm v6: 049fa3e5...)
VOICE=${VOICE:-/home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav}
say() { echo "[prep1870 $(date '+%F %T %Z')] $*"; }
mkdir -p "$D/in" "$TREE/h3tree"

# inputs: the prompt is the text of key ex4, field video_prompt, written without a line end
"$PY" -I -c 'import json, sys; sys.stdout.write(json.load(open(sys.argv[1]))["ex4"]["video_prompt"])' \
  /home/smarton/fasth3/data/t1122/cases.json > "$D/in/prompt.txt"
cp "$FIRST" "$D/in/first.png"; cp "$LAST" "$D/in/last.png"; cp "$VOICE" "$D/in/voice.wav"
(cd "$D/in" && sha256sum -c --quiet - <<'EOF'
f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085  prompt.txt
e5c8efda351bf96d154e3ef7dff513881b8185b7f60feb370e7ab3ff3bded888  voice.wav
EOF
)
for f in first.png last.png; do
  file "$D/in/$f" | grep -q 'PNG image data, 1344 x 768' || { say "STOP: $f is not a 1344x768 PNG: $(file -b "$D/in/$f" | cut -c1-80)"; exit 2; }
done
(cd "$D/in" && sha256sum prompt.txt first.png last.png voice.wav > SHA256SUMS)
say "inputs: $(cut -c1-16,65- "$D/in/SHA256SUMS" | tr '\n' ' ')"

# the device tree's noise files, read from git at the device job's commit
if [ ! -s "$TREE/SHA256SUMS" ]; then
  : > "$TREE/h3tree/__init__.py"
  for f in packing.py conditioning.py; do
    git -C "$R" show "$SHA:models/tt_dit/pipelines/minimax_h3/$f" > "$TREE/h3tree/$f"
  done
  git -C "$R" show "$SHA:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py" > "$TREE/pipeline_minimax_h3.py"
  (cd "$TREE" && sha256sum h3tree/__init__.py h3tree/packing.py h3tree/conditioning.py pipeline_minimax_h3.py > SHA256SUMS)
fi
say "tree files at $SHA: $(wc -l < "$TREE/SHA256SUMS") files"

# start noise: one generator of seed 42, the two picture draws, then video, then sound. The three --expect values
# are the rows task 1808's device job recorded for this stream (data/flash-voice-authors/noise-voice-s42/noise.json).
# EXPECT=0 drops them (only if the tree's draw has changed on purpose; cmp1870.py's START line is then the check).
EXP="--expect-video 86f4a49fd5b0211e64e8 --expect-audio 0373310fab9b8f55dd36 --expect-anchor d53b5df415da332cd106"
[ "${EXPECT:-1}" = 0 ] && EXP=
[ -s "$D/noise-s42/noise.json" ] || "$CPU" "$PY" -I "$X/noise1870.py" --tree "$TREE" --commit "$SHA" --seed 42 \
  --num-frames 243 --height 768 --width 1344 --out "$D/noise-s42" $EXP
say "noise: $(ls "$D/noise-s42" | tr '\n' ' ')"
say "PREP-DONE; next: text1870.sh"
