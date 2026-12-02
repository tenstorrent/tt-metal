#!/bin/bash
# Task 1166: the ComfyUI CPU reference of ErosMax full (v1n), hedgehog start frame ex4 seed 44, 22 frames at
# 448x256, the tree's 50-step list (49 forwards), Euler, shifts 12/3, no guidance, fp32. One process, 4 threads,
# through fasth3-cpu. Safe to rerun: the conditioning and each forward's output are kept and replayed.
# Exit 75: under 140 GB of memory available, or another fp32 reference of this task is running.
set -u
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1125
M=$D/comfy-models
T=/home/smarton/fasth3/data/t1166
OUT=$T/ref/ex4-s44-f22
avail=$(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -le 140 ] && [ ! -e "$OUT/latent-video.npy" ]; then echo "ref1166: $avail GB available, need over 140: not started"; exit 75; fi
cd "$T/tmp" || exit 2
exec "$R/tt-project/harness/bin/fasth3-cpu" env -i HOME=$D/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$D/comfy-venv/bin/python" -I "$R/tt-project/t1166/ref1166.py" --comfy "$D/comfyui" --out "$OUT" \
  --unet /home/sulphur/models/v1/v1n.safetensors --te "$M/qwen3vl_32b_minimax_h3_bf16.safetensors" \
  --vae "$M/minimax_h3_video_vae_fp16.safetensors" --audio-vae "$M/minimax_h3_audio_vae_fp32.safetensors" \
  --prompt-file /home/smarton/fasth3/data/t1124/ex4-prompt.txt --image "$D/frames/ex4-first-448x256.png" \
  --seed 44 --width 448 --height 256 --frames 22 --sampler euler --tree-steps 50 --threads 4
