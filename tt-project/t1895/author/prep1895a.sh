#!/bin/bash
# prep1895a.sh: on the project host, what the authors' fp32 CPU reference renders of task 1895 need and the boxes
# cannot make (they carry no text encoder). Recipe of tt-project/t1792/prep1792.sh, with 243 frames:
#   inputs (prompt files written from the frozen cases1895.json, copies of the frozen pictures), the device tree's
#   noise files at the cohort's retained commit, the start noise per seed (noise1446.py --keyframes 2), the text
#   state per scene (ref1517.py flash --text-only with first + last picture). Then stage1895a.sh sends each scene.
# One process at a time through fasth3-cpu (nice 19, CPUs 16-23, 4 threads). Nothing under the fixture folder is written.
# Launch: SCENES="ex4 ex2" SEEDS="45" setsid nohup bash tt-project/t1895/author/prep1895a.sh >> <log> 2>&1 &
# SEND="ex4:yyz2-c21u08 ex2:yyz2-d26u08": after a scene's text state, stage1895a.sh seed <host> <scene> sends it.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1446; F=$R/tt-project/t1517; X=$R/tt-project/t1895/author
FX=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance
D=/home/smarton/fasth3/data/t1895-author
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python; CPU=$R/tt-project/harness/bin/fasth3-cpu
SHA=bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae; TREE=$D/tree-bd5ff4ccf50e   # MANIFEST.json retained_commit
SCENES=${SCENES:-"ex4 ex2"}; SEEDS=${SEEDS-45}; SEND=${SEND:-}
# Run 7447: TEXT=0 SEEDS= makes the inputs only. Text states and the seed 46 noise are made on a render box
# (text1895a.sh on yyz2-d30u08), never here: no author code and no CPU work on the project host.
TEXT=${TEXT:-1}
say() { echo "[prep1895a $(date -u +%FT%TZ)] $*"; }
mkdir -p "$D/in" "$TREE/h3tree"

# inputs: the prompt text is never printed, only its sha256
for s in $SCENES; do
  "$PY" -I - "$FX/cases1895.json" "$s" "$D/in/$s-prompt.txt" <<'PYEOF'
import hashlib, json, sys
c = json.load(open(sys.argv[1]))[sys.argv[2]]
t = c["video_prompt"]
open(sys.argv[3], "w").write(t)
h = hashlib.sha256(t.encode()).hexdigest()
print(f"prompt {sys.argv[2]}: {len(t)} chars, sha256 {h}, cases file says {c.get('chars')} chars, sha256 {c.get('sha256')}")
PYEOF
  cmp -s "$FX/frames/$s-first.png" "$D/in/$s-first.png" || cp "$FX/frames/$s-first.png" "$D/in/$s-first.png"
  cmp -s "$FX/frames/$s-last.png" "$D/in/$s-last.png" || cp "$FX/frames/$s-last.png" "$D/in/$s-last.png"
done
(cd "$D/in" && sha256sum *.png *-prompt.txt > "$D/INPUTS.sha256")
say "inputs: $(grep -c . "$D/INPUTS.sha256") files, sha256 in $D/INPUTS.sha256"

# the device tree's noise files, read from git at the cohort's commit
if [ ! -s "$TREE/SHA256SUMS" ]; then
  : > "$TREE/h3tree/__init__.py"
  for f in packing.py conditioning.py; do
    git -C "$R" show "$SHA:models/tt_dit/pipelines/minimax_h3/$f" > "$TREE/h3tree/$f"
  done
  git -C "$R" show "$SHA:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py" > "$TREE/pipeline_minimax_h3.py"
  (cd "$TREE" && sha256sum h3tree/__init__.py h3tree/packing.py h3tree/conditioning.py pipeline_minimax_h3.py > SHA256SUMS)
fi
say "tree files at $SHA: $(wc -l < "$TREE/SHA256SUMS") files"

# start noise per seed: two keyframes (first + last); the same files serve every scene of that seed
for k in $SEEDS; do
  [ -s "$D/noise-s$k/noise.json" ] || "$CPU" "$PY" -I "$E/noise1446.py" --tree "$TREE" --commit "$SHA" --seed "$k" \
    --num-frames 243 --height 768 --width 1344 --keyframes 2 --out "$D/noise-s$k"
  (cd "$D/noise-s$k" && sha256sum *.pt noise.json > "$D/noise-s$k.sha256")
  say "noise s$k: $(ls "$D/noise-s$k" | tr '\n' ' ')"
done

# text state per scene (the authors' conditioner; the transformer is not loaded). It does not depend on the seed.
COMMON=(--weights /home/smarton/fasth3/data/flash/fl2va_bf16 --model /home/smarton/models/minimax-h3
  --hyperflow-src /home/smarton/fasth3/data/t1446/src-gh-flash/repo/src --seed 45 --height 768 --width 1344
  --num-frames 243 --lift-min-duration --threads 4)
[ "$TEXT" = 1 ] || { say "PREP-DONE (inputs only)"; exit 0; }
for s in $SCENES; do
  [ -e "$D/text-$s/TEXT-DONE" ] || "$CPU" "$PY" -I "$F/ref1517.py" flash --text-only \
    --out "$D/text-$s" --prompt-file "$D/in/$s-prompt.txt" --image "$D/in/$s-first.png" \
    --last-image "$D/in/$s-last.png" "${COMMON[@]}" 2>&1 | grep -v -i "prompt:" | cut -c1-300
  [ -e "$D/text-$s/TEXT-DONE" ] || { say "STOP: text state $s was not made"; exit 5; }
  say "text state $s: $(sha256sum "$D/text-$s/text-state.pt" | cut -c1-64)"
  for p in $SEND; do
    [ "${p%%:*}" = "$s" ] && { bash "$X/stage1895a.sh" seed "${p##*:}" "$s" || say "send of $s to ${p##*:} failed ($?)"; }
  done
done
say "PREP-DONE"
