#!/bin/bash
# Task 1940, on yyz2-c31u02 (host CPUs only): the reference rig for ErosMax (ComfyUI at the pinned commit, as task
# 1495's job1495.sh sets it up) in /mnt/raid/smarton/fasth3-t1940, from public files only: no token, each file checked
# by sha256 here. Nothing is removed: a half-made folder is moved aside, a wrong file is renamed .bad.
#   rig1940.sh setup <part>...      parts: venv comfy vae v1t te avae up; each ends with setup/rc.<part>
#   rig1940.sh dec <name> <tail>    decode in/<name>.lat.npy with in/<name>.json (the device's rows) with the reference
#                                   VAE in fp32 -> out-dec/<name>[-tailK]/frames.npy (yuv420, as the device returns);
#                                   tail 0 = all latent frames, K = only the last K. Skips what is done (xdec.json).
# CPUS (default 21-31,0,3: the coordinator's update of 16:36 PST 12-15) and THREADS; everything at nice 19, idle io.
# Exit 0 done | 3 staged files differ | 4 set-up failed | 5 a download did not finish | 6 wrong sha256 or usage.
set -u
T=/mnt/raid/smarton/fasth3-t1940; CPUS=${CPUS:-21-31,0,3}; THREADS=${THREADS:-13}
PY=$T/venv/bin/python; M=$T/models
COMFY_REV=89f6f3d5e3c60deb13d82573bd1aeb85908f12e7
H=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a
E=https://huggingface.co/TenStrip/10Eros-Max/resolve/e2411fbe43e7a4629e271aba9aad68fe3a5c0137
U=https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/85a0187096046badc0a71ab6bd6be182ab06c0f4/minimax_h3_latent_upscaler_2d_conv_v1
say() { echo "[rig1940 $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }
[ -d "$T" ] && cd "$T" || { say "no folder $T"; exit 6; }
mkdir -p "$T/home" "$T/tmp" "$T/setup" "$T/dl" "$M"
run() { nice -n 19 ionice -c 3 taskset -c "$CPUS" env -i HOME="$T/home" PATH=/usr/bin:/bin TMPDIR="$T/tmp" PIP_DISABLE_PIP_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES= "$@"; }
aside() { [ ! -e "$1" ] || mv "$1" "$1.bad.$(date +%s)"; }
venv() {  # as task 1495: python3.10 venv and pip from task 1437's pinned list; else uv
  [ -e "$T/venv/OK" ] && { echo "venv: was made before"; return 0; }
  aside "$T/venv"
  if run /usr/bin/python3.10 -I -m venv "$T/venv" && run "$T/venv/bin/python" -I -m pip install -q --no-cache-dir --no-deps \
    --extra-index-url https://download.pytorch.org/whl/cpu -r "$T/code/requirements.txt"; then
    echo "venv: python3.10 -m venv and pip"
  else
    uvb=$(PATH=$PATH:/usr/local/bin:$HOME/.local/bin command -v uv) || { echo "venv: pip failed and there is no uv"; return 4; }
    aside "$T/venv"
    run env UV_CACHE_DIR="$T/uv-cache" "$uvb" venv --python /usr/bin/python3.10 "$T/venv" && run env UV_CACHE_DIR="$T/uv-cache" "$uvb" pip install \
      --python "$T/venv/bin/python" --no-deps --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
      -r "$T/code/requirements.txt" || { echo "venv: pip and uv both failed"; return 4; }
    echo "venv: uv"
  fi
  (cd / && run "$T/venv/bin/python" -I -B -c 'import torch, torchaudio, torchvision, transformers, safetensors, av, einops, numpy, scipy, kornia, spandrel, sentencepiece, PIL, psutil, torchsde; print("venv: imports ok, torch", torch.__version__)') || return 4
  touch "$T/venv/OK"
}
comfy() {  # the pinned commit's tarball, every file against blx04's sha256 list of that commit
  local n=$T/dl/comfyui
  [ -e "$T/comfyui/OK" ] && { echo "comfyui: was made before"; return 0; }
  aside "$T/comfyui"; aside "$n/x"; mkdir -p "$n/x"
  run curl -f -s -S -L --retry 8 --retry-delay 5 --retry-all-errors -o "$n/comfyui.tar.gz" \
    "https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/$COMFY_REV" || { echo "comfyui: download failed"; return 4; }
  run tar -xzf "$n/comfyui.tar.gz" -C "$n/x" --strip-components=1 --no-same-owner || { echo "comfyui: tar failed"; return 4; }
  (cd "$n/x" && sha256sum -c --quiet "$T/code/comfyui.sha256") || { echo "comfyui: a file differs from the list"; return 6; }
  [ "$(find "$n/x" -type f | wc -l)" = "$(grep -c . "$T/code/comfyui.sha256")" ] || { echo "comfyui: file count differs from the list"; return 6; }
  mv "$n/x" "$T/comfyui" && touch "$T/comfyui/OK" && echo "comfyui: commit $COMFY_REV, $(grep -c . "$T/code/comfyui.sha256") files, sha256 ok"
}
get() {  # name url sha256: curl from the pinned revision, sha256 here, hard link into models/
  local n=$1 u=$2 want=$3 f d got rc
  f=${u##*/}; d=$T/dl/$n; mkdir -p "$d"
  if [ ! -e "$d/$f.sha256ok" ]; then
    if [ ! -e "$d/$f" ]; then
      run curl -f -s -S -L --retry 8 --retry-delay 5 --retry-all-errors -C - -o "$d/$f.part" "$u"; rc=$?
      [ $rc = 0 ] || { echo "$n: $f download not finished (curl rc $rc)"; return 5; }
      mv "$d/$f.part" "$d/$f"
    fi
    got=$(run sha256sum "$d/$f" | cut -c1-64)
    [ "$got" = "$want" ] || { mv "$d/$f" "$d/$f.bad"; echo "$n: $f sha256 $got, pinned $want: WRONG (kept as $f.bad)"; return 6; }
    echo "$want" > "$d/$f.sha256ok"
  fi
  [ -e "$M/$f" ] || ln "$d/$f" "$M/$f" || return 4
  echo "$n: $f $(stat -c %s "$d/$f") bytes, sha256 $want ok (from ${u%/*})"
}
part() {
  case $1 in
    venv) venv ;;
    comfy) comfy ;;
    v1t) get v1t "$E/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors" 204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b ;;
    te) get te "$H/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors" 600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d ;;
    vae) get vae "$H/vae/minimax_h3_video_vae_fp16.safetensors" 7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522 ;;
    avae) get avae "$H/vae/minimax_h3_audio_vae_fp32.safetensors" 8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48 ;;
    up) get up "$U/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors" 6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909 ;;
    *) echo "no part $1"; return 6 ;;
  esac
}
waitparts() {  # wait for the rc files of the named parts (another rig1940.sh setup may be making them); 0 when all are 0
  local n rc i
  for n in "$@"; do
    i=0
    while [ ! -s "$T/setup/rc.$n" ] && [ $i -lt 720 ]; do sleep 10; i=$((i + 1)); done
    rc=$(head -n 1 "$T/setup/rc.$n" 2> /dev/null); [ "${rc:-99}" = 0 ] || { say "part $n: rc ${rc:-none}"; return 4; }
  done
}
cmd=${1:-}; shift
case $cmd in
  setup)
    (cd "$T" && sha256sum -c --quiet MANIFEST.sha256) || { say "the staged files differ from MANIFEST.sha256"; exit 3; }
    say "set-up of $* on $(hostname -s), cores $CPUS; /mnt/raid free $(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
    for n in "$@"; do
      rc=$(head -n 1 "$T/setup/rc.$n" 2> /dev/null)
      [ "${rc:-}" = 0 ] && continue
      rm -f "$T/setup/rc.$n"
      (part "$n"; echo $? > "$T/setup/rc.$n.tmp"; mv "$T/setup/rc.$n.tmp" "$T/setup/rc.$n") > "$T/setup/log.$n" 2>&1 &
    done
    wait
    bad=0
    for n in "$@"; do
      rc=$(head -n 1 "$T/setup/rc.$n" 2> /dev/null); rc=${rc:-99}
      tail -n 4 "$T/setup/log.$n" 2> /dev/null | cut -c1-300 | sed "s/^/[setup] /"
      say "set-up part $n: rc $rc"
      [ "$rc" = 0 ] || [ $bad != 0 ] || bad=$rc
    done
    say "set-up end: rc $bad; /mnt/raid free $(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
    case $bad in 0 | 5 | 6) exit $bad ;; *) exit 4 ;; esac
    ;;
  dec)
    name=$1; tail=${2:-0}
    case "$tail$THREADS" in *[!0-9]* | "") say "tail and THREADS are whole numbers"; exit 6 ;; esac
    out=$T/out-dec/$name; [ "$tail" = 0 ] || out=$out-tail$tail
    [ -s "$out/xdec.json" ] && { say "decode $name tail $tail was done before: $(head -c 300 "$out/xdec.json")"; exit 0; }
    waitparts venv comfy vae || exit 4
    [ -s "$T/in/$name.lat.npy" ] && [ -s "$T/in/$name.json" ] || { say "no in/$name.lat.npy or in/$name.json"; exit 6; }
    mkdir -p "$out"
    say "decode $name tail $tail: $THREADS threads on cores $CPUS, load $(cut -d' ' -f1-3 /proc/loadavg), MemAvailable $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) G"
    t0=$(date +%s)
    (cd / && run env OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" "$PY" -I -B "$T/code/xdec1940.py" --comfy "$T/comfyui" \
      --vae "$M/minimax_h3_video_vae_fp16.safetensors" --lat "$T/in/$name.lat.npy" --json "$T/in/$name.json" --out "$out" \
      --threads "$THREADS" --tail "$tail"); rc=$?
    say "decode $name tail $tail: rc $rc in $(($(date +%s) - t0)) s, load $(cut -d' ' -f1-3 /proc/loadavg)"
    exit $rc
    ;;
  *) say "usage: rig1940.sh setup <part>... | dec <name> <tail>"; exit 6 ;;
esac
