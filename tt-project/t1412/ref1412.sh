#!/bin/bash
# Task 1412: one piece of the card's two-pass workflow for old Eros (beta 7 fix 1, the file served as h3-10eros) on
# CPU (ComfyUI's node code, fp32), through fasth3-cpu.
# usage: ref1412.sh [extra ref1412.py options, e.g. --noise-only or --max-forwards 1]
# exit: 0 the clip is whole, 7 a forward was kept and the next piece goes on, 75 too little memory to start.
set -u
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1125
T=/home/smarton/fasth3/data/t1412
M=$T/comfy-models
OUT=${REF1412_OUT:-$T/ref/ex4-s44-f39-card-olderos}
NEED=${REF1412_NEED_GB:-150}
avail=$(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt "$NEED" ]; then echo "ref1412: $avail GB available, need $NEED: not started"; exit 75; fi
mkdir -p "$OUT" "$T/tmp" "$T/venv-home"
cd "$T/tmp" || exit 2
exec "$R/tt-project/harness/bin/fasth3-cpu" env -i HOME=$T/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$D/comfy-venv/bin/python" -I -B "$R/tt-project/t1412/ref1412.py" --comfy "$D/comfyui" --up-code "$R/tt-project/t1094" --out "$OUT" \
  --unet /home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors \
  --te "$M/qwen3vl_32b_minimax_h3_bf16.safetensors" \
  --vae "$M/minimax_h3_video_vae_fp16.safetensors" --audio-vae "$M/minimax_h3_audio_vae_fp32.safetensors" \
  --up-weights /home/smarton/fasth3/data/t1037/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors \
  --prompt-file /home/smarton/fasth3/data/t1124/ex4-prompt.txt \
  --image /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg \
  --seed 44 --width 1344 --height 768 --low-width 736 --low-height 416 --frames 39 --steps 8 --refine-steps 3 \
  --refine-denoise 0.3 --shift-video 12 --shift-audio 3 --threads 4 "$@"
