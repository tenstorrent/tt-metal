#!/bin/bash
# t915 chain: Sol-H3-VAE CPU reference decodes of task 792's saved 10Eros-Max latents (6 s and 10 s, seeds 0 and 1),
# then per clip the mp4s, the sheet and VBench. CPU only: every step goes through fasth3-cpu or fasth3-score.
# Safe to rerun: a finished decode is skipped, a cut one resumes from its last layer checkpoint, scored clips are skipped.
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t915
T=$ROOT/tt-project/t915
PY=$ROOT/python_env/bin/python
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
SCORE=$ROOT/tt-project/harness/bin/fasth3-score
OUT=$D/out/full
SHEET=/home/smarton/fasth3/private/sol-h3-vae-sheet
W=$D/sol-h3-vae/sol_h3_vae.safetensors
WANT=8658f1e85b5997c4ba716406a2f148bfa36cf97d4d5fcd402c7bd341f54e77a1
LAT=/home/smarton/fasth3/data/t792/lat
OURS=/home/smarton/fasth3/data/t792/out/seam/o64/planes
cd "$ROOT" || exit 2
mkdir -p "$OUT/mp4" "$OUT/vb" "$SHEET"
say() { echo "[chain915 $(TZ=America/Los_Angeles date '+%m-%d %H:%M %Z')] $*"; }
got=$("$CPU" sha256sum "$W" | cut -d' ' -f1)
[ "$got" = "$WANT" ] || { say "weights sha256 $got is not $WANT"; exit 3; }
say "weights sha256 ok"
scorepid=
sheet() { "$CPU" "$PY" -I "$T/sheet915.py" --results "$OUT/results.jsonl" --out "$SHEET" --mp4-dir "$OUT/mp4" --vb-dir "$OUT/vb"; }
cell() { # tag seed frames [driver options]
  local tag=$1 seed=$2 frames=$3
  shift 3
  say "decode $tag"
  "$CPU" "$PY" -I "$T/solref915.py" --code "$D/sol-h3-vae/code/sol_h3_vae" --weights "$W" \
    --vae-config /home/smarton/models/minimax-h3/vae/config.json --latent "$LAT/c14_s$seed.pt" \
    --ours "$OURS/c14_s$seed.npy" --out "$OUT" --tag "$tag" "$@" || { say "decode $tag failed"; return 1; }
  "$CPU" "$PY" -I "$T/export915.py" --ours "$OURS/c14_s$seed.npy" --sol "$OUT/$tag.npy" --frames "$frames" \
    --out-dir "$OUT/mp4" --tag "$tag" || { say "export $tag failed"; return 1; }
  sheet || say "sheet failed after $tag"
  # one scoring list at a time, beside the next decode (scoring has its own CPUs and places)
  [ -n "$scorepid" ] && wait "$scorepid"
  printf '%s\n' "$OUT/mp4/${tag}_ours.mp4 t915_${tag}_ours - $OUT/vb/${tag}_ours.vb.log" \
    "$OUT/mp4/${tag}_sol.mp4 t915_${tag}_sol - $OUT/vb/${tag}_sol.vb.log" > "$OUT/vb/$tag.list"
  "$SCORE" --local --list "$OUT/vb/$tag.list" > "$OUT/vb/$tag.score.log" 2>&1 &
  scorepid=$!
  say "cell $tag done; scoring started"
  local r; r=$("$CPU" "$PY" -I "$T/row915.py" "$OUT/results.jsonl" "$tag" 2>&1 | tail -1)
  ttp note "t915 $tag, Sol-H3-VAE on CPU against our decode of the same latents, first pass: $r; sheet $SHEET/index.html" > /dev/null 2>&1 || true
  ttp progress report result --key "t915-$tag" "Sol-H3-VAE CPU reference decode against ours: $r" > /dev/null 2>&1 || true
}
rc=0
cell c14_s0_6s 0 153 --latents 47 --compare-frames 153 || rc=1
cell c14_s1_6s 1 153 --latents 47 --compare-frames 153 || rc=1
cell c14_s0_10s 0 243 || rc=1
cell c14_s1_10s 1 243 || rc=1
[ -n "$scorepid" ] && wait "$scorepid"
sheet || rc=1
say "chain done rc $rc"
exit $rc
