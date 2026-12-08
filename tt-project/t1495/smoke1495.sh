#!/bin/bash
# Task 1495: light checks of ref1495.py on blx04 (under 10 minutes of 4-thread compute in all), through fasth3-cpu.
#   smoke1495.sh N <out>   one forward of pass 1 at a tiny size (192x128 then 320x192, 22 frames), arm N. The text
#                          conditioning is the 22-frame run's cond.pt (task 1342: same prompt, same text encoder
#                          file); the text encode alone took 386 s at 4 threads there.
#   smoke1495.sh W <out>   arm W up to node 11's tokenizer call (--tokens-only): the reference picture's resize, its
#                          VAE encode and the tokens. The text encoder's forward with the picture is left to the
#                          render host, where it is the first stage and fails within minutes if it fails.
set -eu
ARM=$1
OUT=$2
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data
M=$D/t1342/comfy-models
mkdir -p "$OUT/home"
EXTRA="--max-forwards 1"
if [ "$ARM" = N ]; then
  for f in cond.pt text.json; do [ -e "$OUT/$f" ] || cp "$D/t1342/ref/ex4-s44-f22-card/$f" "$OUT/$f"; done
else
  EXTRA="--tokens-only"
fi
exec "$R/tt-project/harness/bin/fasth3-cpu" env -i HOME="$OUT/home" PATH=/usr/bin:/bin OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$D/t1125/comfy-venv/bin/python" -I -B "$R/tt-project/t1495/ref1495.py" --comfy "$D/t1125/comfyui" \
  --up-code "$R/tt-project/t1094" --out "$OUT" --unet /home/sulphur/models/v1/v1t.safetensors \
  --te "$M/qwen3vl_32b_minimax_h3_bf16.safetensors" --vae "$M/minimax_h3_video_vae_fp16.safetensors" \
  --audio-vae "$M/minimax_h3_audio_vae_fp32.safetensors" \
  --up-weights "$D/t1037/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors" \
  --prompt-file "$D/t1124/ex4-prompt.txt" --image /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg \
  --arm "$ARM" --seed 43 --low-width 192 --low-height 128 --width 320 --height 192 --frames 22 --threads 4 $EXTRA
