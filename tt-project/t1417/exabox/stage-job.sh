#!/bin/bash
# task 1417 staging on an exabox node (CPU only, no device is opened): a venv with CPU torch for the authors' ComfyUI and the
# weights from Hugging Face, each in its own folder under dl/, checked by sha256. It ends by itself before the job's limit.
# exit 0 all staged, 9 more to fetch (run it again: it goes on), 3 a wrong sha256, 4 the venv failed
set -uo pipefail
T=/data/smarton/fasth3/t1417; F=/data/smarton/fasth3; J=$T/jobs/stage; END=$((SECONDS + ${STAGE_SECONDS:-1440}))
echo "stage start $(date -u +%FT%TZ) on $(hostname -s)"

venv() {
  local V=$T/venv PY
  [ -e $V/OK ] && { echo "venv: already built"; return 0; }
  export UV_CACHE_DIR=$F/uv-cache UV_PYTHON_INSTALL_DIR=$F/uv-python
  PY=$(ls $F/uv-python/cpython-3.10.*-linux-x86_64-gnu/bin/python3.10 2> /dev/null | tail -1)
  rm -rf $V
  if command -v uv > /dev/null && [ -n "$PY" ]; then
    echo "venv with uv and $PY"
    nice -n 19 uv venv --python "$PY" $V && nice -n 19 uv pip install --python $V/bin/python --no-deps \
      --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r $T/bin/requirements.txt || return 4
  else
    echo "venv with python3 -m venv"
    python3 -m venv $V && $V/bin/python -m pip install -q --no-deps --extra-index-url https://download.pytorch.org/whl/cpu \
      -r $T/bin/requirements.txt || return 4
  fi
  (cd / && CUDA_VISIBLE_DEVICES= $V/bin/python -I -c 'import torch, torchaudio, torchvision, transformers, safetensors, av, einops, numpy, scipy, kornia, spandrel, sentencepiece, PIL, psutil, torchsde
print("venv ok: python", __import__("sys").version.split()[0], "torch", torch.__version__, "threads", torch.get_num_threads())') || return 4
  touch $V/OK
}

get() {  # folder url file sha256: 0 staged, 9 not finished, 3 wrong hash
  local d=$T/dl/$1 u=$2 f=$3 want=$4 left rc got
  mkdir -p $d
  [ -e $d/$f.sha256ok ] && { echo "$1: already staged"; return 0; }
  if [ ! -e $d/$f ]; then
    left=$((END - SECONDS)); [ $left -gt 30 ] || { echo "$1: no time left in this job"; return 9; }
    env -i PATH=/usr/bin:/bin HOME=$d timeout $left curl -f -s -S -L --retry 5 --retry-delay 5 -C - -o $d/$f.part "$u"; rc=$?
    [ $rc = 0 ] || { echo "$1: fetch not finished (curl rc $rc), $(stat -c %s $d/$f.part 2> /dev/null || echo 0) bytes so far"; return 9; }
    mv $d/$f.part $d/$f
  fi
  got=$(sha256sum $d/$f | cut -d' ' -f1)
  if [ "$got" = "$want" ]; then echo $got > $d/$f.sha256ok; echo "$1: $f $(stat -c %s $d/$f) bytes, sha256 ok"; return 0; fi
  echo "$1: WRONG sha256 $got, wanted $want"; mv $d/$f $d/$f.bad; return 3
}

run() { local n=$1; shift; ( "$@"; echo $? > $J/rc.$n ) > $J/log.$n 2>&1 & }
B=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a
REV=e2411fbe43e7a4629e271aba9aad68fe3a5c0137; RF=10Eros_Max_h3_TURBO_ref2va_beta2.safetensors
R2V=$(curl -f -s -S --retry 3 "https://huggingface.co/api/models/TenStrip/10Eros-Max/tree/$REV?recursive=true" | python3 -I -c '
import json, sys, urllib.parse
for e in json.load(sys.stdin):
    if e.get("path", "").endswith(sys.argv[1]):
        print(urllib.parse.quote(e["path"]), (e.get("lfs") or {}).get("oid", ""), e.get("size", ""))' $RF | head -1)
echo "ref2va file in the repository listing: ${R2V:-not found, the root path is tried}"
R2VP=${R2V%% *}; [ -n "$R2VP" ] || R2VP=$RF
if [ "${STAGE_ONLY:-}" = r2v ]; then  # called from a render job: only the ref2va file, in the foreground
  get r2v https://huggingface.co/TenStrip/10Eros-Max/resolve/$REV/$R2VP $RF 6eb3b291a448cbfeed00328ea075c8f43551b1835af606a0ccae421765a122d4
  exit $?
fi
rm -f $J/rc.*
run venv venv
run te get te $B/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors qwen3vl_32b_minimax_h3_bf16.safetensors 600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d
run vae get vae $B/vae/minimax_h3_video_vae_fp16.safetensors minimax_h3_video_vae_fp16.safetensors 7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522
run avae get avae $B/vae/minimax_h3_audio_vae_fp32.safetensors minimax_h3_audio_vae_fp32.safetensors 8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48
run up get up https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors 6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909
wait
bad=0; more=0
for n in venv te vae avae up; do
  r=$(cat $J/rc.$n 2> /dev/null || echo 9); echo "== $n rc $r: $(tail -3 $J/log.$n | tr '\n' ' ' | cut -c1-300)"
  [ $n = up ] && continue   # the upscaler is only for the two-pass card recipe
  case $r in 0) ;; 3 | 4) bad=$r ;; *) more=1 ;; esac
done
[ $bad = 0 ] || { echo "stage failed ($bad) $(date -u +%FT%TZ)"; exit $bad; }
[ $more = 0 ] || { echo "stage: more to fetch $(date -u +%FT%TZ)"; exit 9; }
{ date -u +%FT%TZ; hostname -s; ls -l $T/dl/*/*.safetensors; grep . $T/dl/*/*.sha256ok; } > $T/STAGED
echo "STAGED $(date -u +%FT%TZ)"
