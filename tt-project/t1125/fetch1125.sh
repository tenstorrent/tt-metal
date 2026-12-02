#!/bin/bash
# Task 1125: ComfyUI's own H3 text encoder and VAE files (Comfy-Org/MiniMax-H3 at 4b53a35, public, no token), for the R2 reference.
set -u
D=/home/smarton/fasth3/data/t1125/comfy-models
B=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a
cd $D || exit 2
rc=0
for f in vae/minimax_h3_audio_vae_fp32.safetensors vae/minimax_h3_video_vae_fp16.safetensors text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors; do
  o=$(basename $f)
  env -i PATH=/usr/bin:/bin HOME=$D curl -s -S -L --retry 5 --retry-delay 5 -C - -o $o.part $B/$f && mv $o.part $o || rc=1
done
[ $rc = 0 ] && sha256sum *.safetensors > SHA256SUMS && echo FETCH1125 ok
exit $rc
