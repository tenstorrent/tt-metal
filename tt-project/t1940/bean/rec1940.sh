#!/bin/bash
# Task 1940: the served ErosMax fast recipe in the authors' code on CPU (code/ref1940.py), in my own folder
# /mnt/raid/smarton/fasth3-t1940 of the box it is called on, with the rig that rig1940.sh setup made there.
#   rec1940.sh cond <out>   (yyz2-c31u02: text encoder and VAE) the conditioning of both passes -> rec/<out>/cond-p1.pt,
#                           cond-p2.pt, guides.json
#   rec1940.sh rec <out>    (yyz2-c21u08) the two passes to latents, no VAE: rec/<out>/p1-fwd-*.npy, p2-fwd-*.npy,
#                           done-latents.json. It goes on from its own saves (each forward, and blocks inside one).
#                           WAITPID=<pid>: first waits until that process (task 1895's render) has ended.
#   rec1940.sh look <out>   one line: LOOK alive=<my rec1940.sh runs of out> cond=<0|1> done=<0|1> fwd=<files> up=<boot>
# CPUS, THREADS; NOISE=device (default: the device's start noise staged in in/noise) or own (the script draws it);
# EXTRA: more arguments for ref1940.py (a small size for a try-out); UNET: the low-step file fetched for the device
# jobs (one copy for both). nice 19, idle io. Exit: ref1940.py's own, 3 staged files differ, 6 usage or a missing file.
set -u
T=/mnt/raid/smarton/fasth3-t1940; CPUS=${CPUS:-21-31,0,3}; THREADS=${THREADS:-13}; NOISE=${NOISE:-device}
PY=$T/venv/bin/python; M=$T/models; UNET=${UNET:-/mnt/raid/smarton/fasth3-t1936/v1t.safetensors}
# SIZE=tiny: the try-out of the whole path at a small size with the script's own noise
[ "${SIZE:-}" = tiny ] && { NOISE=own; EXTRA="--low-width 192 --low-height 128 --width 320 --height 192 --frames 22"; }
say() { echo "[rec1940 $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }
run() { nice -n 19 ionice -c 3 taskset -c "$CPUS" env -i HOME="$T/home" PATH=/usr/bin:/bin TMPDIR="$T/tmp" CUDA_VISIBLE_DEVICES= "$@"; }
cmd=${1:-}; name=${2:-}
case "$name" in "" | *[!A-Za-z0-9_-]*) say "usage: rec1940.sh cond|rec|look <out>"; exit 6 ;; esac
out=$T/rec/$name
if [ "$cmd" = look ]; then
  n=0
  for c in /proc/[0-9]*/cmdline; do
    [ -O "${c%/cmdline}" ] || continue
    l=$(tr '\0' ' ' < "$c" 2> /dev/null) || continue
    case "$l" in *"bin/rec1940.sh cond $name "* | *"bin/rec1940.sh rec $name "*) n=$((n + 1)) ;; esac
  done
  c=0; [ -s "$out/cond-p1.pt" ] && [ -s "$out/cond-p2.pt" ] && [ -s "$out/guides.json" ] && c=1
  d=0; [ -s "$out/done-latents.json" ] && d=1
  f=$(cd "$out" 2> /dev/null && ls p?-fwd-?.json 2> /dev/null | tr '\n' ',')
  echo "LOOK alive=$n cond=$c done=$d fwd=${f:-none} up=$(uptime -s | tr ' ' T) load=$(cut -d' ' -f1 /proc/loadavg)"
  exit 0
fi
[ -d "$T" ] && cd "$T" || { say "no folder $T"; exit 6; }
sha256sum -c --quiet MANIFEST-rec.sha256 || { say "the staged files differ from MANIFEST-rec.sha256"; exit 3; }
for p in venv comfy; do [ "$(head -n 1 "$T/setup/rc.$p" 2> /dev/null)" = 0 ] || { say "rig part $p is not made"; exit 6; }; done
mkdir -p "$out" "$T/home" "$T/tmp"
if [ "$NOISE" = device ]; then
  for f in noise.json noise-device.json p1-noise-video.npy p1-noise-audio.npy p2-noise-video.npy p2-noise-audio.npy; do
    [ -s "$out/$f" ] && continue
    cp "$T/in/noise/$f" "$out/$f.part" && mv "$out/$f.part" "$out/$f" || { say "no in/noise/$f"; exit 6; }
  done
fi
# Attention: ComfyUI's default on CPU (attention_sub_quad: at most 4096 queries a slice, memory bounded; task 1495 ran
# the 10 s clip with it at 140 GB peak). SPLIT=1 adds --split-attn (attention_split): it sizes its slices from the free
# memory and, on CPU, where no OOM exception comes, the kernel kills the run (rec-s42-r1..r3, rc 137 after 90 s).
common="--comfy $T/comfyui --up-code $T/code --out $out --threads $THREADS $([ "${SPLIT:-0}" = 1 ] && echo --split-attn) ${EXTRA:-}"
py() { (cd / && run env OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" REF1940_SAVE_EVERY="${SAVE_EVERY:-900}" "$PY" -I -B "$T/code/ref1940.py" $common "$@"); }
t0=$(date +%s)
case $cmd in
  cond)
    [ -s "$out/cond-p1.pt" ] && [ -s "$out/cond-p2.pt" ] && [ -s "$out/guides.json" ] && { say "cond $name was made before"; exit 0; }
    for f in "$M/qwen3vl_32b_minimax_h3_bf16.safetensors" "$M/minimax_h3_video_vae_fp16.safetensors" "$T/in/home.png" "$T/in/prompt.txt"; do
      [ -s "$f" ] || { say "no $f"; exit 6; }
    done
    say "cond $name: $THREADS threads on cores $CPUS, load $(cut -d' ' -f1-3 /proc/loadavg), MemAvailable $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) G"
    py --cond-only --te "$M/qwen3vl_32b_minimax_h3_bf16.safetensors" --vae "$M/minimax_h3_video_vae_fp16.safetensors" \
      --image "$T/in/home.png" --prompt-file "$T/in/prompt.txt"; rc=$?
    ;;
  rec)
    [ -s "$out/done-latents.json" ] && { say "rec $name was done before"; exit 0; }
    [ -s "$out/cond-p1.pt" ] && [ -s "$out/cond-p2.pt" ] || { say "no cond files in $out"; exit 6; }
    [ "$(head -n 1 "$T/setup/rc.up" 2> /dev/null)" = 0 ] && [ -s "$UNET" ] || { say "no upscaler or no $UNET"; exit 6; }
    if [ -n "${WAITPID:-}" ]; then
      i=0
      while [ -d "/proc/$WAITPID" ]; do [ $((i % 20)) = 0 ] && say "waiting for process $WAITPID to end"; i=$((i + 1)); sleep 30; done
      say "process $WAITPID has ended; a minute for its files"; sleep 60
    fi
    say "rec $name: $THREADS threads on cores $CPUS, load $(cut -d' ' -f1-3 /proc/loadavg), MemAvailable $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) G, /mnt/raid free $(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
    py --no-decode --unet "$UNET" --up-weights "$M/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"; rc=$?
    ;;
  *) say "usage: rec1940.sh cond|rec|look <out>"; exit 6 ;;
esac
say "$cmd $name: rc $rc in $(($(date +%s) - t0)) s, load $(cut -d' ' -f1-3 /proc/loadavg), /mnt/raid free $(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
exit $rc
