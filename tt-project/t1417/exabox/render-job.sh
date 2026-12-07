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
NODE=${SLURMD_NODENAME:-$(hostname -s)}
# before each forward after a piece's first: step aside (exit 9, state kept) when another user's job waits for this node
YIELD="env PATH=$PATH ${SLURM_CONF:+SLURM_CONF=$SLURM_CONF }bash $T/bin/others1417.sh $NODE pending"
echo "queue check: $(command -v squeue || echo 'no squeue on PATH'); others waiting for $NODE now: $($YIELD 2>&1 | head -3 | tr '\n' '|')"
# the published ref2va file (Jared's shape, a later arm) is fetched beside this render, so it does not gate the first clip
R2V=$T/dl/r2v/10Eros_Max_h3_TURBO_ref2va_beta2.safetensors; FP=
if [ ! -e $R2V.sha256ok ]; then
  if [ "$UNET" = "$R2V" ]; then  # this arm needs it: fetched first, in the foreground
    STAGE_ONLY=r2v STAGE_SECONDS=$((MINUTES * 60 - 900)) bash $T/jobs/stage/job.sh > "$OUT/r2v-fetch.log" 2>&1 || { tail -2 "$OUT/r2v-fetch.log" | cut -c1-200; exit 9; }
  else  # its own process group, ended with this piece
    STAGE_ONLY=r2v STAGE_SECONDS=$((MINUTES * 60 - 600)) setsid nice -n 19 bash $T/jobs/stage/job.sh > "$OUT/r2v-fetch.log" 2>&1 &
    FP=$!
  fi
fi
[ -e "$UNET" ] || { echo "the model file $UNET is not staged"; exit 76; }
echo "piece start $(date -u +%FT%TZ) node $(hostname -s) key $KEY threads $TH minutes $MINUTES"
echo "== piece start $(date -u +%FT%TZ) node $(hostname -s) threads $TH minutes $MINUTES" >> "$OUT/run.log"
env -i HOME=$T/venv-home PATH=/usr/bin:/bin OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH CUDA_VISIBLE_DEVICES= REF1417_DEADLINE=$DEADLINE \
  REF1417_YIELD_CMD="$YIELD" \
  $T/venv/bin/python -I -B $T/bin/ref1417.py --comfy $T/comfyui --up-code $T/bin/t1094 --out "$OUT" --unet "$UNET" \
  --te $T/dl/te/qwen3vl_32b_minimax_h3_bf16.safetensors --vae $T/dl/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio-vae $T/dl/avae/minimax_h3_audio_vae_fp32.safetensors \
  --up-weights $T/dl/up/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors \
  --prompt-file $T/in/ex4-prompt.txt --image $T/in/first.jpg --seed "$SEED" --width 1344 --height 768 --low-width 736 --low-height 416 \
  --frames 107 --steps 8 --refine-steps 3 --refine-denoise 0.3 --shift-video 12 --shift-audio 3 --threads $TH $EXTRA >> "$OUT/run.log" 2>&1
rc=$?
if [ -n "$FP" ]; then
  if kill -0 $FP 2> /dev/null; then kill -- -$FP 2> /dev/null; echo "ref2va fetch not finished in this piece (it goes on in the next)"; fi
  tail -2 "$OUT/r2v-fetch.log" | cut -c1-200
fi
echo "piece end $(date -u +%FT%TZ) rc $rc"
tail -6 "$OUT/run.log" | cut -c1-300
exit $rc
