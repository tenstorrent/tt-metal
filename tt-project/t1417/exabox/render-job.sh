#!/bin/bash
# task 1417: one piece of a CPU render with the authors' ComfyUI on an exabox node (no device is opened). The settings come
# from job.env beside this script (written by sub1417.sh). The python ends by itself at the piece's deadline with its state kept.
# exit 0 the clip is whole, 7 or 8 state kept and more to do, else a failure
set -uo pipefail
J=$(cd "$(dirname "$0")" && pwd); . "$J/job.env"
T=/data/smarton/fasth3/t1417; OUT=$T/ref/$KEY; TH=${THREADS:-$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)}
mkdir -p "$OUT" $T/venv-home
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 120 ] || { echo "only $avail GB of memory available (a render needs 113 GB+)"; exit 75; }
DEADLINE=$(($(date +%s) + MINUTES * 60 - 240))
echo "piece start $(date -u +%FT%TZ) node $(hostname -s) key $KEY threads $TH minutes $MINUTES"
echo "== piece start $(date -u +%FT%TZ) node $(hostname -s) threads $TH minutes $MINUTES" >> "$OUT/run.log"
env -i HOME=$T/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH CUDA_VISIBLE_DEVICES= REF1417_DEADLINE=$DEADLINE \
  $T/venv/bin/python -I -B $T/bin/ref1417.py --comfy $T/comfyui --up-code $T/bin/t1094 --out "$OUT" --unet "$UNET" \
  --te $T/dl/te/qwen3vl_32b_minimax_h3_bf16.safetensors --vae $T/dl/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio-vae $T/dl/avae/minimax_h3_audio_vae_fp32.safetensors \
  --up-weights $T/dl/up/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors \
  --prompt-file $T/in/ex4-prompt.txt --image $T/in/first.jpg --seed "$SEED" --width 1344 --height 768 --low-width 736 --low-height 416 \
  --frames 107 --steps 8 --refine-steps 3 --refine-denoise 0.3 --shift-video 12 --shift-audio 3 --threads $TH $EXTRA >> "$OUT/run.log" 2>&1
rc=$?
echo "piece end $(date -u +%FT%TZ) rc $rc"
tail -6 "$OUT/run.log" | cut -c1-300
exit $rc
