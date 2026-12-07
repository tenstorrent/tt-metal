#!/usr/bin/env bash
# Task 1438, blx04, CPU only (each step through fasth3-cpu: one process, 4 threads, nice 19, CPUs 16-23):
#   1. text-state.pt of the real request (prompt and both pictures at 1344x768), which the box render reads;
#   2. the tree's start noise at the small size; 3. the small dry run of the whole tool (448x256, 124 frames,
#   first+last pictures, the tree's noise, 4 forwards, x0 after each forward decoded, the last one too).
# A step whose output exists is skipped, so a relaunch resumes.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1438; D=/home/smarton/fasth3/data/t1438
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
TREE=$D/tree-51a4e808; COMMIT=51a4e808fa4c
LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
IN=(--prompt-file /home/smarton/fasth3/data/t1185/inputs/ex4-prompt.txt
    --image /home/smarton/fasth3/data/t1205/frames/ex4-first.png
    --last-image /home/smarton/fasth3/data/t1205/frames/ex4-last.png
    --hyperflow-src /home/smarton/fasth3/data/t1124/src-gh-hyperflow/repo/src
    --model /home/smarton/models/minimax-h3 --weights "$LORA" --seed 44 --threads 4)
mkdir -p "$D/home"
say() { echo "[prep1438 $(date -u +%FT%TZ)] $*"; }
run() { env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1438 "$R/tt-project/harness/bin/fasth3-cpu" "$@"; }

if [ ! -e "$D/ref-s44/text-state.pt" ]; then
  mkdir -p "$D/ref-s44"
  say "text state of the real request"
  run "$PY" -I "$E/ref1438.py" r3 --text-only --out "$D/ref-s44" "${IN[@]}" --height 768 --width 1344 --num-frames 175 \
    > "$D/text-s44.log" 2>&1 || { say "text state failed: $(tail -n 5 "$D/text-s44.log")"; exit 3; }
fi
say "text state: $(sha256sum "$D/ref-s44/text-state.pt" | cut -c1-16) $(stat -c %s "$D/ref-s44/text-state.pt") bytes"

if [ ! -e "$D/noise-small-s44/noise.json" ]; then
  say "small noise"
  run "$PY" -I "$E/noise1438.py" --tree "$TREE" --commit "$COMMIT" --seed 44 --num-frames 124 --height 256 --width 448 \
    --keyframes 2 --out "$D/noise-small-s44" > "$D/noise-small-s44.log" 2>&1 \
    || { say "small noise failed: $(tail -n 5 "$D/noise-small-s44.log")"; exit 4; }
fi

if [ ! -e "$D/dry-small/DONE" ]; then
  mkdir -p "$D/dry-small"
  say "small dry run"
  run "$PY" -I "$E/ref1438.py" r3 --out "$D/dry-small" "${IN[@]}" --height 256 --width 448 --num-frames 124 \
    --noise-dir "$D/noise-small-s44" --x0-decode-last > "$D/dry-small.log" 2>&1 \
    || { say "small dry run failed: $(tail -n 20 "$D/dry-small.log")"; exit 5; }
fi
say "small dry run done"
grep -E "equal|differ|DIFFER|forward [0-9]+:|x0 after|decode check|ref.yuv|decoded in|render done|done:" "$D/dry-small/run.log" | cut -c1-400
touch "$D/prep.ok"
