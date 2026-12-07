#!/bin/bash
# t1417: copy the text encoder, the two VAEs and the upscaler from blx04 to exabox's shared /data while the node is busy,
# so the staging batch only builds the venv and checks sha256. A file appears under its name only when whole (rsync's
# temp name), so a staging batch that runs meanwhile either sees no file (and fetches it itself) or the whole file.
set -u
X=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn
T=/data/smarton/fasth3/t1417
M=/home/smarton/fasth3/data/t1412/comfy-models
UP=/home/smarton/fasth3/data/t1037/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors
say() { echo "[$(TZ=America/Los_Angeles date '+%H:%M:%S PST')] $*"; }
"$X" ssh "mkdir -p $T/dl/te $T/dl/vae $T/dl/avae $T/dl/up" < /dev/null || { say "mkdir failed"; exit 1; }
rc=0
for pair in "$UP:up" "$M/minimax_h3_audio_vae_fp32.safetensors:avae" "$M/minimax_h3_video_vae_fp16.safetensors:vae" "$M/qwen3vl_32b_minimax_h3_bf16.safetensors:te"; do
    src=${pair%%:*}; dst=${pair##*:}
    say "copy $(basename "$src") ($(stat -c %s "$src") bytes) to $T/dl/$dst/"
    for try in 1 2 3; do
        timeout 5400 rsync -a --partial-dir=.rsync-partial -e "ssh $("$X" opts)" "$src" "exabox-login:$T/dl/$dst/" < /dev/null && break
        say "rsync try $try failed"; sleep 60
        [ $try = 3 ] && rc=1
    done
done
say "done rc=$rc"
exit $rc
