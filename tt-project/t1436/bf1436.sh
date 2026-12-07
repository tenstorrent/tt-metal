#!/bin/bash
# Task 1436, on a Beanfield box, host CPU only: the arms of arms.txt one after another, each a chain of pieces (one forward
# a piece, kept on disk, so a stop or a power cycle resumes at the next forward). Files only under /home/smarton/fasth3-ref1436.
# No device, power, clock, TDP or PCIe access; never the weka client's cores.
# usage: [BF1436_SMOKE=1] bf1436.sh   (started with ttp detach --remote <box> <name> --dir /home/smarton/fasth3-ref1436/job)
# arms.txt line: KEY SEED RECIPE UNET WANT_VIDEO16 WANT_AUDIO16 PYFILE  (RECIPE card, served4 or r2v4; UNET a file under
#   models/; WANT_*: the device twin's start-noise hashes, - for the authors' own draw; PYFILE under code/). It is read again
#   before each arm: the next arm is the first line whose folder ref/KEY has neither done.json nor chain-failed.
# results.txt: one line per event worth a wake (NOISE, RATE, SMOKE, FAILED, DONE); rows.txt: one line per piece.
# job/stop (written by guard1436.sh or by us when Quad asks for the box): the driver leaves before the next forward (exit 4).
# exit: 0 every arm whole, 4 left on job/stop, 5 an arm failed, 6 the files never arrived, 9 a weka core inside our cores.
set -u
B=/home/smarton/fasth3-ref1436
CPUS=${BF1436_CPUS:-6-31}; TH=${BF1436_THREADS:-26}
SCPUS=${BF1436_SCPUS:-0,3,4,5}; STH=4
FULL="--width 1344 --height 768 --low-width 736 --low-height 416 --frames 107"
TINY="--width 736 --height 416 --low-width 736 --low-height 416 --frames 39"
Q7A=10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
say() { echo "$(date -u +%FT%TZ) $*"; echo "$(date -u +%FT%TZ) $*" >> "$B/driver.log"; }
res() { echo "$(date -u +%FT%TZ) $*" >> "$B/results.txt"; sync "$B/results.txt"; say "result: $*"; }
row() { echo "$(date -u +%FT%TZ) $*" >> "$B/rows.txt"; sync "$B/rows.txt"; }
await() {  # await FILE TRIES: 30 s a try
  local n=0
  while [ ! -e "$1" ]; do n=$((n + 1)); [ "$n" -gt "$2" ] && return 1; sleep 30; done
}
py() {  # py CPUS THREADS PYFILE OUT SEED UNET options...
  local cpus=$1 th=$2 pyf=$3 out=$4 seed=$5 unet=$6; shift 6
  ( cd "$B/tmp" && exec taskset -c "$cpus" env -i HOME="$B/home" PATH=/usr/bin:/bin OMP_NUM_THREADS="$th" MKL_NUM_THREADS="$th" \
      "$B/comfy-venv/bin/python" -I -B "$B/code/$pyf" --comfy "$B/comfyui" --up-code "$B/code/t1094" --out "$out" \
      --unet "$B/models/$unet" --te "$B/models/qwen3vl_32b_minimax_h3_bf16.safetensors" \
      --vae "$B/models/minimax_h3_video_vae_fp16.safetensors" --audio-vae "$B/models/minimax_h3_audio_vae_fp32.safetensors" \
      --up-weights "$B/models/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors" \
      --prompt-file "$B/in/ex4-prompt.txt" --image "$B/in/first.jpg" --seed "$seed" --steps 8 --refine-steps 3 \
      --refine-denoise 0.3 --shift-video 12 --shift-audio 3 --threads "$th" "$@" ) < /dev/null
}
extra_of() {
  case $1 in
    card) echo "" ;;
    served4) echo "--one-pass 4 --sampler euler" ;;
    r2v4) echo "--one-pass 4 --sampler euler --ref-image $B/in/first.jpg" ;;
    *) return 1 ;;
  esac
}
smoke() {  # smoke NAME UNET options...: a whole small clip in one process, on the spare cores
  local name=$1 unet=$2; shift 2
  local o=$B/ref/smoke-$name t0 rc
  [ -e "$o/done.json" ] && return 0
  mkdir -p "$o"; t0=$(date +%s)
  py "$SCPUS" "$STH" ref1436.py "$o" 44 "$unet" $TINY "$@" >> "$o/run.log" 2>&1
  rc=$?
  if [ -e "$o/done.json" ]; then say "smoke $name whole in $(( $(date +%s) - t0 )) s"; row "smoke-$name whole in $(( $(date +%s) - t0 )) s (small shape, $STH threads on cpus $SCPUS)"
  else res "FAILED smoke $name: rc $rc in $(( $(date +%s) - t0 )) s ($(tail -n 1 "$o/run.log" | cut -c1-300))"; fi
}

mkdir -p "$B/job" "$B/tmp" "$B/home" "$B/ref"
old=$(cat "$B/job/driver.pid" 2>/dev/null)
if [ -n "$old" ] && grep -qa bf1436 "/proc/$old/cmdline" 2>/dev/null; then echo "a driver already runs here (pid $old)"; exit 3; fi
echo $$ > "$B/job/driver.pid"; rm -f "$B/job/driver.rc"
trap 'echo $? > "$B/job/driver.rc"' EXIT
# the weka client's cores, read from its affinity: a weka process pinned to at most 8 cpus must sit on 1, 2 or their siblings
for p in $(ps -eo pid,comm | awk '$2 ~ /^weka/ {print $1}'); do
  aff=$(taskset -cp "$p" 2>/dev/null | sed 's/.*: //'); [ -n "$aff" ] || continue
  cpus=""; for part in ${aff//,/ }; do cpus="$cpus $(seq "${part%-*}" "${part#*-}" | tr '\n' ' ')"; done
  set -- $cpus; [ $# -le 8 ] || continue
  for c in "$@"; do
    case $c in 1|2|33|34) ;; *) say "weka process $p is pinned to cpu $c, outside 1, 2, 33, 34: not starting"; exit 9 ;; esac
  done
  wk="${wk:-} $p:$aff"
done
say "driver $$ on $(hostname): render cpus $CPUS ($TH threads), spare cpus $SCPUS; weka pinned:${wk:- none read}"
await "$B/small.done" 240 || { say "code and venv never arrived"; exit 6; }
mkdir -p "$B/tmp" "$B/home" "$B/ref"
# the device twin's start noise, for every arm that names it; run again before each arm, so an arm added later gets it too
noise_stage() {
while read -r key seed recipe unet wv wa pyf; do
  [ -n "${key:-}" ] && [ "${wv:--}" != "-" ] || continue
  out=$B/ref/$key
  [ -e "$out/noise-device.json" ] && continue
  [ -e "$out/chain-failed" ] && continue
  mkdir -p "$out"
  if ls "$out" | grep -q -- '-fwd-'; then echo "a forward was kept before the twin's start noise was set" > "$out/chain-failed"; res "FAILED $key: forwards without noise-device.json"; continue; fi
  extra=$(extra_of "$recipe") || continue
  [ -e "$out/noise.json" ] || py "$SCPUS" "$STH" "$pyf" "$out" "$seed" "$unet" $FULL $extra --noise-only >> "$out/run.log" 2>&1
  if [ ! -e "$out/noise.json" ]; then
    if [ -e "$B/push.done" ]; then echo "no noise.json" > "$out/chain-failed"; res "FAILED $key: --noise-only kept no noise.json ($(tail -n 1 "$out/run.log" | cut -c1-300))"
    else say "$key: --noise-only kept no noise.json before the weights were there ($(tail -n 1 "$out/run.log" | cut -c1-200)); again after them"; fi
    continue
  fi
  ( cd "$B/tmp" && exec taskset -c "$SCPUS" env -i HOME="$B/home" PATH=/usr/bin:/bin OMP_NUM_THREADS=$STH \
      "$B/comfy-venv/bin/python" -I -B "$B/code/devnoise1436.py" "$out" "$seed" "$wv" "$wa" ) < /dev/null >> "$out/run.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then res "NOISE $key: the device twin's start noise $wv / $wa is set"
  else echo "devnoise rc $rc" > "$out/chain-failed"; res "FAILED $key: start noise, devnoise1436.py rc $rc ($(tail -n 1 "$out/run.log" | cut -c1-300))"; fi
done < <(grep -v '^#' "$B/arms.txt")
}
noise_stage
await "$B/push.done" 720 || { say "the weights never arrived"; exit 6; }
if [ "${BF1436_SMOKE:-0}" = 1 ]; then
  ( smoke served4 "$Q7A" --one-pass 4 --sampler euler
    if grep -q ' r2v4 ' "$B/arms.txt"; then
      await "$B/models/q7r.safetensors" 480 && smoke r2v4 q7r.safetensors --one-pass 4 --sampler euler --ref-image "$B/in/first.jpg"
    fi ) &
fi
failed=0
while :; do
  noise_stage
  arm=""
  while read -r key seed recipe unet wv wa pyf; do
    [ -n "${key:-}" ] || continue
    if [ ! -e "$B/ref/$key/done.json" ] && [ ! -e "$B/ref/$key/chain-failed" ]; then arm=$key; break; fi
  done < <(grep -v '^#' "$B/arms.txt")
  [ -n "$arm" ] || break
  out=$B/ref/$key; mkdir -p "$out"
  if ! extra=$(extra_of "$recipe"); then echo "unknown recipe $recipe" > "$out/chain-failed"; failed=1; res "FAILED $key: unknown recipe $recipe"; continue; fi
  if [ "${wv:--}" != "-" ] && [ ! -e "$out/noise-device.json" ]; then echo "no device start noise" > "$out/chain-failed"; failed=1; res "FAILED $key: the twin's start noise was not set"; continue; fi
  await "$B/models/$unet" 480 || { echo "no unet file $unet" > "$out/chain-failed"; failed=1; res "FAILED $key: $unet never arrived"; continue; }
  say "start $key (seed $seed, $recipe, $pyf, $TH threads on cpus $CPUS)"
  n=0; bad=0; first=1; rc=0
  while :; do
    if [ -e "$B/job/stop" ]; then res "YIELD $key: job/stop is set ($(head -c 160 "$B/job/stop" | tr '\n' ' ')); left with $(ls "$out" | grep -c -- '-fwd-[0-9]*\.json$') forwards kept, state on disk"; exit 4; fi
    n=$((n + 1)); t0=$(date +%s)
    py "$CPUS" "$TH" "$pyf" "$out" "$seed" "$unet" $FULL $extra --max-forwards 1 >> "$out/run.log" 2>&1
    rc=$?; dt=$(( $(date +%s) - t0 ))
    kept=$(ls "$out" | grep -c -- '-fwd-[0-9]*\.json$')
    last=$(ls -t "$out"/p?-fwd-*.json 2>/dev/null | head -1)
    secs=$([ -n "$last" ] && grep -o '"seconds": [0-9.]*' "$last" | head -1 | cut -d' ' -f2)
    row "$key piece $n rc $rc in $dt s; forwards kept $kept; newest ${last##*/} ${secs:--} s; $TH threads on cpus $CPUS"
    case $rc in
      0) break ;;
      7|8) bad=0
         if [ $first = 1 ] && [ -n "$last" ]; then first=0; res "RATE $key: ${last##*/} took ${secs:--} s (piece $dt s with the stages before it), $TH threads on cpus $CPUS, forwards kept $kept"; fi ;;
      *) bad=$((bad + 1)); if [ $bad -ge 2 ]; then echo "piece rc $rc twice" > "$out/chain-failed"; break; fi; sleep 60 ;;
    esac
  done
  if [ -e "$out/done.json" ]; then res "DONE $key in $n pieces"
  else
    [ -e "$out/chain-failed" ] || echo "rc $rc without done.json" > "$out/chain-failed"
    failed=1; res "FAILED $key: piece $n rc $rc ($(tail -n 1 "$out/run.log" | cut -c1-300))"
  fi
done
wait
say "no arm left; failed=$failed"
[ $failed = 0 ] || exit 5
exit 0
