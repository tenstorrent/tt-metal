#!/bin/bash
# task 1513, on yyz2-d35u08 (host CPU only): decode-only set-up for the authors' float32 video VAE decode.
# venv from the pinned wheels (task 1437's requirements.txt), ComfyUI commit 89f6f3d checked against comfyui.sha256, the video VAE
# from its public Hugging Face source, checked against sha256. Everything under /mnt/raid/smarton/fasth3-t1513; nothing else touched.
set -uo pipefail
B=/mnt/raid/smarton/fasth3-t1513; CP=0,3-31
cd "$B" || exit 2
mkdir -p dl home tmp job
echo $$ > job/fetch.pid; rm -f job/fetch.rc; trap 'echo $? > job/fetch.rc' EXIT
say() { echo "$(date -u +%FT%TZ) $*"; }
run() { taskset -c $CP nice -n 19 env -i HOME=$B/home PATH=/usr/bin:/bin TMPDIR=$B/tmp PIP_DISABLE_PIP_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES= "$@"; }
V=$B/comfy-venv
if [ ! -e $V/OK ]; then
  rm -rf $V
  run python3 -I -m venv $V && run $V/bin/python -I -m pip install -q --no-cache-dir --no-deps \
    --extra-index-url https://download.pytorch.org/whl/cpu -r $B/code/requirements.txt || { say "venv failed"; exit 4; }
  (cd / && run $V/bin/python -I -c 'import torch, torchvision, safetensors, av, einops, numpy, scipy, kornia, spandrel, PIL, psutil, torchsde, transformers
print("venv ok: torch", torch.__version__, "threads", torch.get_num_threads())') || exit 4
  touch $V/OK
fi
C=$B/comfyui; N=$B/dl/comfyui
if [ ! -e $C/OK ]; then
  rm -rf $N $C; mkdir -p $N/x
  run curl -f -s -S -L --retry 8 --retry-delay 5 --retry-all-errors -o $N/c.tar.gz https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/89f6f3d5e3c60deb13d82573bd1aeb85908f12e7 || exit 4
  run tar -xzf $N/c.tar.gz -C $N/x --strip-components=1 --no-same-owner || exit 4
  (cd $N/x && run sha256sum -c --quiet $B/code/comfyui.sha256 > $N/check.txt 2>&1) || { say "comfyui differs: $(head -n 3 $N/check.txt | tr '\n' ' ')"; exit 3; }
  mv $N/x $C && touch $C/OK && rm -f $N/c.tar.gz
  say "comfyui ok"
fi
f=minimax_h3_video_vae_fp16.safetensors; want=7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522
if [ ! -e dl/$f.ok ]; then
  run curl -f -s -S -L --retry 8 --retry-delay 5 --retry-all-errors -C - -o dl/$f.part https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/vae/$f || { say "vae fetch not finished"; exit 9; }
  mv dl/$f.part dl/$f
  got=$(run sha256sum dl/$f | cut -d' ' -f1)
  [ "$got" = "$want" ] || { say "vae WRONG sha $got"; exit 3; }
  touch dl/$f.ok
fi
say "vae ok $(stat -c %s dl/$f) bytes"
touch $B/fetch.done; say "fetch done"
