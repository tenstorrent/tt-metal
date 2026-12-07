#!/bin/bash
# One piece of a 4 s (107 frames) CPU reference render with the card's two-pass workflow (task 1417; from t1412/ref1412.sh).
# usage: ref1417.sh [extra ref1412.py options, e.g. --max-forwards 1]
# env: REF1417_OUT (out folder), REF1417_SEED (44), REF1417_UNET (old Eros), REF1417_PY (t1412/ref1412.py), REF1417_NEED_GB (150),
#      REF1417_EXTRA (more options, split on spaces; e.g. '--one-pass 4 --sampler euler' with REF1417_PY=t1417/ref1417.py)
# exit: 0 the clip is whole, 7 a forward was kept and the next piece goes on, 75 too little memory to start.
set -u
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1125
T=/home/smarton/fasth3/data/t1417
M=/home/smarton/fasth3/data/t1412/comfy-models
SEED=${REF1417_SEED:-44}
OUT=${REF1417_OUT:-$T/ref/ex4-s$SEED-f107-card-olderos}
UNET=${REF1417_UNET:-/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors}
PY=${REF1417_PY:-$R/tt-project/t1412/ref1412.py}
NEED=${REF1417_NEED_GB:-150}
W=$R/tt-project/harness/bin/fasth3-cpu
# Threads: the wrapper's own cap of 4 until it takes FASTH3_CPU_THREAD_CAP (the entry for order 3556, up to 12 threads), then 8
# (coordinator's order of 23:02 PST 12-06: never around the wrapper's cap).
if grep -q FASTH3_CPU_THREAD_CAP "$W"; then TH=${REF1417_THREADS:-8}; export FASTH3_CPU_THREAD_CAP=$TH; else TH=4; fi
avail=$(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt "$NEED" ]; then echo "ref1417: $avail GB available, need $NEED: not started"; exit 75; fi
mkdir -p "$OUT" "$T/tmp" "$T/venv-home"
cd "$T/tmp" || exit 2
echo "ref1417: $TH threads"
exec "$W" env -i HOME=$T/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH \
  "$D/comfy-venv/bin/python" -I -B "$PY" --comfy "$D/comfyui" --up-code "$R/tt-project/t1094" --out "$OUT" \
  --unet "$UNET" \
  --te "$M/qwen3vl_32b_minimax_h3_bf16.safetensors" \
  --vae "$M/minimax_h3_video_vae_fp16.safetensors" --audio-vae "$M/minimax_h3_audio_vae_fp32.safetensors" \
  --up-weights /home/smarton/fasth3/data/t1037/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors \
  --prompt-file /home/smarton/fasth3/data/t1124/ex4-prompt.txt \
  --image /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg \
  --seed "$SEED" --width 1344 --height 768 --low-width 736 --low-height 416 --frames 107 --steps 8 --refine-steps 3 \
  --refine-denoise 0.3 --shift-video 12 --shift-audio 3 --threads $TH ${REF1417_EXTRA:-} "$@"
