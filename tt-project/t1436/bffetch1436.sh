#!/bin/bash
# task 1436, on a Beanfield box (host CPU only): the render's own venv from the pinned wheels of blx04's venv, and the weights from
# their public Hugging Face sources (no token), each in its own folder under dl/, linked into models/ only when its sha256 equals
# blx04's copy. Why not rsync from blx04: the ssh route to these boxes is a tunnel (127.0.0.1:224x on blx04) that carried
# 0.03-0.2 MB/s on 12-07 03:30 PST, while the box read Hugging Face at 190 MB/s. Nothing is written outside this folder.
# usage: bffetch1436.sh [card] [r2v]   card: wait for the kept state from blx04 (state.done) before push.done
#                                      r2v: the published ref2va file (linked as models/q7r.safetensors) in place of q7a
# marks: small.done (venv built), push.done (weights checked); logs job/fetch.log, job/fetch/log.*; a failure is a FAILED row
set -uo pipefail
B=/home/smarton/fasth3-ref1436; J=$B/job/fetch; CP=0,3-31
cd "$B" || exit 2
mkdir -p "$J" dl models home tmp
old=$(cat job/fetch.pid 2>/dev/null)
if [ -n "$old" ] && [ "$old" != $$ ] && [ -r "/proc/$old/cmdline" ] && tr '\0' ' ' < "/proc/$old/cmdline" | grep -q bffetch1436; then echo "already running as $old"; exit 3; fi
echo $$ > job/fetch.pid; rm -f job/fetch.rc; trap 'echo $? > job/fetch.rc' EXIT
say() { echo "$(date -u +%FT%TZ) $*"; }
res() { echo "$(date -u +%FT%TZ) $*" >> results.txt; }
run() { taskset -c $CP env -i HOME=$B/home PATH=/usr/bin:/bin TMPDIR=$B/tmp PIP_DISABLE_PIP_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES= "$@"; }
venv() {
  local V=$B/comfy-venv
  [ -e $V/OK ] && { say "venv: already built"; return 0; }
  rm -rf $V
  run python3 -I -m venv $V && run $V/bin/python -I -m pip install -q --no-cache-dir --no-deps \
    --extra-index-url https://download.pytorch.org/whl/cpu -r $B/code/requirements.txt || return 4
  (cd / && run $V/bin/python -I -c 'import torch, torchaudio, torchvision, transformers, safetensors, av, einops, numpy, scipy, kornia, spandrel, sentencepiece, PIL, psutil, torchsde
print("venv ok: python", __import__("sys").version.split()[0], "torch", torch.__version__, "threads", torch.get_num_threads())') || return 4
  run $V/bin/python -I -m pip install --no-input -q --no-cache-dir imageio-ffmpeg==0.6.0 || return 4
  touch $V/OK
}
comfy() {  # the ComfyUI tree of commit 89f6f3d from GitHub, kept only when every file equals blx04's tree (code/comfyui.sha256)
  local C=$B/comfyui N=$B/dl/comfyui
  [ -e $C/OK ] && { say "comfyui: already there"; return 0; }
  rm -rf $N $C; mkdir -p $N/x
  run curl -f -s -S -L --retry 8 --retry-delay 5 --retry-all-errors -o $N/c.tar.gz https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/89f6f3d5e3c60deb13d82573bd1aeb85908f12e7 || return 4
  run tar -xzf $N/c.tar.gz -C $N/x --strip-components=1 --no-same-owner || return 4
  (cd $N/x && run sha256sum -c --quiet $B/code/comfyui.sha256 > $N/check.txt 2>&1) || { say "comfyui: differs from blx04's tree: $(head -n 3 $N/check.txt | tr '\n' ' ')"; return 3; }
  [ "$(cd $N/x && find . -type f | wc -l)" = "$(grep -c . $B/code/comfyui.sha256)" ] || { say "comfyui: file count differs from blx04's tree"; return 3; }
  mv $N/x $C && touch $C/OK && rm -f $N/c.tar.gz
  say "comfyui: $(grep -c . $B/code/comfyui.sha256) files equal blx04's tree"
}
get() {  # folder url file sha256 [name in models/, - for none]: 0 staged, 9 not finished, 3 wrong hash
  local d=$B/dl/$1 u=$2 f=$3 want=$4 as=${5:-$3} rc got
  mkdir -p $d
  if [ ! -e $d/$f.sha256ok ]; then
    if [ ! -e $d/$f ]; then
      run curl -f -s -S -L --retry 8 --retry-delay 5 --retry-all-errors -C - -o $d/$f.part "$u"; rc=$?
      [ $rc = 0 ] || { say "$1: fetch not finished (curl rc $rc), $(stat -c %s $d/$f.part 2>/dev/null || echo 0) bytes so far"; return 9; }
      mv $d/$f.part $d/$f
    fi
    got=$(run sha256sum $d/$f | cut -d' ' -f1)
    [ "$got" = "$want" ] || { say "$1: WRONG sha256 $got, wanted $want"; mv $d/$f $d/$f.bad; return 3; }
    echo $got > $d/$f.sha256ok
  fi
  [ "$as" = - ] || ln -f $d/$f $B/models/$as
  say "$1: $f $(stat -c %s $d/$f) bytes, sha256 ok"
}
bg() { local n=$1; shift; ( "$@"; echo $? > $J/rc.$n ) > $J/log.$n 2>&1 & }
H=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a
E=https://huggingface.co/TenStrip/10Eros-Max/resolve/e2411fbe43e7a4629e271aba9aad68fe3a5c0137
U=https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/85a0187096046badc0a71ab6bd6be182ab06c0f4/minimax_h3_latent_upscaler_2d_conv_v1
say "fetch start on $(hostname -s), args: $*"
rm -f $J/rc.*
bg venv venv
bg comfy comfy
case " $* " in
  *" r2v "*) U1=q7r; bg q7r get q7r $E/10Eros_Max_h3_ref2va_beta2_pruned.safetensors 10Eros_Max_h3_ref2va_beta2_pruned.safetensors f2b985d2bc7fc6fe13c28ee555bfa3c9cece99a05d2f407f916e6faf9292e455 q7r.safetensors ;;
  *) U1=q7a; bg q7a get q7a $E/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors 10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors 8a670bf9962e7379946f10bede480d3e603d0d1ed2ab02c22d36398f4c796a29 ;;
esac
bg te get te $H/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors qwen3vl_32b_minimax_h3_bf16.safetensors 600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d
bg vae get vae $H/vae/minimax_h3_video_vae_fp16.safetensors minimax_h3_video_vae_fp16.safetensors 7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522
bg avae get avae $H/vae/minimax_h3_audio_vae_fp32.safetensors minimax_h3_audio_vae_fp32.safetensors 8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48
bg up get up $U/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors 6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909
( while [ ! -e $J/rc.venv ] || [ ! -e $J/rc.comfy ]; do sleep 5; done; if [ "$(cat $J/rc.venv)" = 0 ] && [ "$(cat $J/rc.comfy)" = 0 ]; then touch $B/small.done; echo "$(date -u +%FT%TZ) small.done"; fi ) &
wait
bad=""
for n in venv comfy $U1 te vae avae up; do
  r=$(cat $J/rc.$n 2>/dev/null || echo 9); say "== $n rc $r: $(tail -n 2 $J/log.$n | tr '\n' ' ' | cut -c1-300)"
  [ "$r" = 0 ] || bad="$bad $n:$r($(tail -n 1 $J/log.$n | cut -c1-160))"
done
[ -z "$bad" ] || { res "FAILED fetch on $(hostname -s):$bad"; say "fetch failed:$bad"; exit 5; }
case " $* " in *" card "*)
  i=0; while [ ! -e $B/state.done ] && [ $i -lt 120 ]; do sleep 30; i=$((i + 1)); done
  if [ -e $B/state.done ]; then say "kept state from blx04 is here: $(cat $B/state.done | tr '\n' ' ')"; else say "kept state from blx04 did not arrive in 60 min: the card clip starts from its first forward"; fi ;;
esac
touch $B/push.done; say "push.done"
say "fetch done"
