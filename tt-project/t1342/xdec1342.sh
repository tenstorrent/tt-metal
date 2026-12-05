#!/bin/bash
# Task 1342: the all-off device twin's final latents through the reference VAE on CPU, one fasth3-cpu call (with the
# cpu.want yield of refchain1342.sh). usage: xdec1342.sh [<label-token>, default full-card] [inner]
# post1342.sh calls it with `inner` inside its own fasth3-cpu hold (one wait for the place, not two: the chain
# takes the place back for a whole forward between two holds). Called without `inner` while post1342.sh will follow
# (the relay and the early measure do), it leaves the decode to that call.
set -u
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1125
T=/home/smarton/fasth3/data/t1342
N=${1:-full-card}
SRC=$T/out/${N%%-*}
OUT=$T/out/xdec/$N
[ -s "$SRC/$N.lat.npy" ] && [ -s "$SRC/$N.json" ] || { echo "xdec1342: no latents of $N yet"; exit 3; }
[ -s "$OUT/xdec.json" ] && { echo "xdec1342: $N already decoded"; exit 0; }
[ "${2:-}" = inner ] || [ "${2:-}" = alone ] || { echo "xdec1342: $N is decoded inside post1342.sh's hold"; exit 0; }
avail=$(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 60 ] || { echo "xdec1342: $avail GB available, need 60: not started"; exit 75; }
mkdir -p "$OUT" "$T/tmp" "$T/venv-home"
cd "$T/tmp" || exit 2
hold=("$R/tt-project/harness/bin/fasth3-cpu")
if [ "${2:-}" = inner ]; then hold=(); else touch "$T/cpu.want"; trap 'rm -f "$T/cpu.want"' EXIT; fi
"${hold[@]}" env -i HOME=$T/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$D/comfy-venv/bin/python" -I -B "$R/tt-project/t1342/xdec1342.py" --comfy "$D/comfyui" \
  --vae "$T/comfy-models/minimax_h3_video_vae_fp16.safetensors" --lat "$SRC/$N.lat.npy" --json "$SRC/$N.json" --out "$OUT"
