#!/bin/bash
# Task 1188: the ComfyUI CPU reference of Sulphur 3 (s3.safetensors), hedgehog start frame ex4 seed 44, 22 frames
# at 448x256, the tree's 50-step list (49 forwards), Euler, shifts 12/3, no guidance, fp32. One process, 4 threads,
# through fasth3-cpu (nice 19, CPUs 16-23). Safe to rerun: the conditioning and each forward's output are kept
# and replayed. From task 1166's ref1166.sh; the ComfyUI clone, its Python environment and the encoder and VAE
# files are tasks 1124's and 1125's, read only.
# Exit 75: under 240 GB of memory available at the start (the spec's stop condition).
# Exit 3: after two forwards the whole run was projected over 6 hours (sizing.json in the output folder).
set -u
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1125
M=$D/comfy-models
T=/home/smarton/fasth3/data/t1188
OUT=$T/ref/ex4-s44-f22
avail=$(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt 240 ] && [ ! -e "$OUT/latent-video.npy" ]; then echo "ref1188: $avail GB available, need 240: not started"; exit 75; fi
cd "$T/tmp" || exit 2
exec "$R/tt-project/harness/bin/fasth3-cpu" env -i HOME=$D/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$D/comfy-venv/bin/python" -I "$R/tt-project/t1188/ref1188.py" --comfy "$D/comfyui" --out "$OUT" \
  --unet /home/smarton/models/sulphur-3/s3.safetensors --te "$M/qwen3vl_32b_minimax_h3_bf16.safetensors" \
  --vae "$M/minimax_h3_video_vae_fp16.safetensors" --audio-vae "$M/minimax_h3_audio_vae_fp32.safetensors" \
  --prompt-file /home/smarton/fasth3/data/t1124/ex4-prompt.txt --image "$D/frames/ex4-first-448x256.png" \
  --seed 44 --width 448 --height 256 --frames 22 --sampler euler --tree-steps 50 --threads 4 --stop-hours 6
