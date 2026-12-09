#!/usr/bin/env bash
# Task 1495, on a Beanfield box: one 10 s clip of the card's two-pass workflow on the authors' ComfyUI code on CPU
# (ref1495.py --arm W|N --decode-p1; seed 43 and every other setting are the driver's defaults), one forward a piece.
# Started from blx04 by go1495.sh:
#   ttp detach --remote <box> --dir <T>/detach <job> -- env ARM=W CPUS=4-31 THREADS=28 bash <T>/bin/job1495.sh
# 1. set-up, once (marker <T>/setup.ok): the staged files against MANIFEST.sha256, a Python 3.10 environment from the
#    pinned list, ComfyUI at the pinned commit checked file by file, the five weight files by curl from the pinned
#    Hugging Face revisions (no token), each checked by sha256 here; the check lines are printed in this log.
# 2. the piece loop: each piece is one driver process (`python -I -B`, `env -i`, taskset on cores 4-31, 28 threads,
#    nice 19, idle I/O) with --max-forwards 1: it computes one forward, saves it and exits 7. Between pieces the stop
#    file <T>/STOP is read: when it is there the job ends with exit 75 and every kept forward stays in <T>/out-<ARM>
#    (a new start replays them). <T>/STOP-NOW (made by hand only) ends the running piece at once: the job sends TERM
#    to the driver process it started itself, by its recorded pid, and the forward under way is lost.
#    Log lines: "forward p1 3/8: 4165.2 s (p1-fwd-2.json)" for each kept forward, "piece N rc R in S s; ..." a piece.
# Env: ARM (W or N), CPUS (inside 4-31), THREADS (28 at most), SLICE (0, or seconds a piece, 1800 at least: the
# driver then also saves a block checkpoint and exits 8 after that time; off by default), SPLIT (1: --split-attn),
# LIMIT_S (seconds of driver time for the clip, default 115200 = 32 h, summed over restarts in out-<ARM>/spent).
# For a stub test only: T1495 (a folder under /tmp), PY, NF, POLL, NEED_GB, WATCHDOG.
# Exit: 0 clip done (243 frames) | 3 staged files differ from the manifest | 4 Python environment or ComfyUI set-up
# failed | 5 a download did not finish | 6 a sha256 is wrong, too little memory, bad ARM, THREADS, CPUS, SLICE or
# folder, or another job1495.sh runs here | 8 the driver failed (first error line in this log) or too many pieces |
# 9 the driver said done but the frames are not all there | 75 stopped on the stop file, state saved | 76 stopped at
# once, the forward under way is lost | 77 over the time limit, state saved.
set -uo pipefail
T=${T1495:-/mnt/raid/smarton/fasth3-t1495}
export T1495=$T  # the watchdog reads it
case "$T" in /mnt/raid/smarton/fasth3-t1495 | /home/smarton/fasth3-d26u08/cpu1495 | /tmp/*) ;; *) echo "job1495: folder $T is not allowed"; exit 6 ;; esac
ARM=${ARM:-}; CPUS=${CPUS:-4-31}; THREADS=${THREADS:-28}; SLICE=${SLICE:-0}; SPLIT=${SPLIT:-0}
LIMIT_S=${LIMIT_S:-115200}; NF=${NF:-243}; POLL=${POLL:-10}; NEED_GB=${NEED_GB:-220}; WATCHDOG=${WATCHDOG:-1}
PY=${PY:-$T/venv/bin/python}; DRV=$T/code/ref1495.py; M=$T/models; OUT=$T/out-$ARM
COMFY_REV=89f6f3d5e3c60deb13d82573bd1aeb85908f12e7
H=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a
E=https://huggingface.co/TenStrip/10Eros-Max/resolve/e2411fbe43e7a4629e271aba9aad68fe3a5c0137
U=https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/85a0187096046badc0a71ab6bd6be182ab06c0f4/minimax_h3_latent_upscaler_2d_conv_v1
say() { echo "[job1495 $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }

case "$ARM" in W | N) ;; *) say "ARM must be W or N"; exit 6 ;; esac
case "$THREADS$SLICE$LIMIT_S$NF$POLL$NEED_GB" in *[!0-9]* | "") say "THREADS, SLICE, LIMIT_S, NF, POLL and NEED_GB are whole numbers"; exit 6 ;; esac
[ "$THREADS" -ge 1 ] && [ "$THREADS" -le 28 ] || { say "THREADS=$THREADS: 1 to 28 only"; exit 6; }
[ "$SLICE" = 0 ] || [ "$SLICE" -ge 1800 ] || { say "SLICE=$SLICE: 0 or 1800 s at least (the driver leaves its decode 900 s before the deadline)"; exit 6; }
for part in $(echo "$CPUS" | tr ',' ' '); do  # never CPUs 0-3 or 32-35
  lo=${part%-*}; hi=${part#*-}
  case "$lo$hi" in *[!0-9]* | "") say "CPUS=$CPUS is not readable"; exit 6 ;; esac
  # yyz2-d26u08, shared with every project: the highest cores (coordinator, 00:45 EST 12-09)
  { { [ "$lo" -ge 4 ] && [ "$hi" -le 31 ]; } || { [ "$T" = /home/smarton/fasth3-d26u08/cpu1495 ] && [ "$lo" -ge 40 ] && [ "$hi" -le 63 ]; }; } && [ "$lo" -le "$hi" ] || { say "CPUS=$CPUS: cores 4-31 only"; exit 6; }
done
[ -d "$T" ] && cd "$T" || { say "no folder $T"; exit 6; }
[ ! -e "$T/arm" ] || grep -qx "$ARM" "$T/arm" || { say "$T was staged for arm $(head -c 20 "$T/arm"), not $ARM"; exit 6; }
mkdir -p "$OUT" "$T/home" "$T/tmp" "$T/setup" "$T/dl" "$M"
old=$(head -n 1 "$OUT/pid" 2> /dev/null)
[ -z "$old" ] || [ "$old" = $$ ] || ! grep -q job1495.sh "/proc/$old/cmdline" 2> /dev/null || { say "job1495.sh runs here already (pid $old)"; exit 6; }
echo $$ > "$OUT/pid"; hostname -s > "$OUT/node"
say "start: arm $ARM on $(hostname -s), cores $CPUS, $THREADS threads, folder $T, pid $$"

# ---- 1. set-up (nothing is removed: a half-made folder is moved aside, a wrong file is renamed .bad)
run() { taskset -c "$CPUS" env -i HOME="$T/home" PATH=/usr/bin:/bin TMPDIR="$T/tmp" PIP_DISABLE_PIP_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES= "$@"; }
aside() { [ ! -e "$1" ] || mv "$1" "$1.bad.$(date +%s)"; }
venv() {  # as task 1437: python3.10 venv and pip from the pinned list; else uv, as task 1469
  local uvb
  [ -e "$T/venv/OK" ] && return 0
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
  [ -e "$T/comfyui/OK" ] && return 0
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
    got=$(sha256sum "$d/$f" | cut -c1-64)
    [ "$got" = "$want" ] || { mv "$d/$f" "$d/$f.bad"; echo "$n: $f sha256 $got, pinned $want: WRONG (kept as $f.bad)"; return 6; }
    echo "$want" > "$d/$f.sha256ok"
  fi
  ln -f "$d/$f" "$M/$f" || return 5
  echo "$n: $f $(stat -c %s "$d/$f") bytes, sha256 $want ok (from ${u%/*})"
}
bg() { local n=$1; shift; ("$@"; echo $? > "$T/setup/rc.$n") > "$T/setup/log.$n" 2>&1 & }
PARTS="venv comfy v1t te vae avae up"
if [ ! -e "$T/setup.ok" ]; then
  say "set-up: staged files, Python environment, ComfyUI $COMFY_REV, five weight files by curl (no token)"
  (cd "$T" && sha256sum -c --quiet MANIFEST.sha256) || { say "the staged files differ from MANIFEST.sha256"; exit 3; }
  rm -f "$T"/setup/rc.*
  bg venv venv
  bg comfy comfy
  bg v1t get v1t "$E/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors" 204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b
  bg te get te "$H/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors" 600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d
  bg vae get vae "$H/vae/minimax_h3_video_vae_fp16.safetensors" 7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522
  bg avae get avae "$H/vae/minimax_h3_audio_vae_fp32.safetensors" 8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48
  bg up get up "$U/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors" 6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909
  wait
  bad=0
  for n in $PARTS; do
    rc=$(head -n 1 "$T/setup/rc.$n" 2> /dev/null); rc=${rc:-99}
    tail -n 6 "$T/setup/log.$n" | cut -c1-300 | sed "s/^/[setup] /"
    say "set-up part $n: rc $rc"
    [ "$rc" = 0 ] || [ $bad != 0 ] || bad=$rc
  done
  case $bad in 0) ;; 4 | 5 | 6) say "set-up failed"; exit $bad ;; *) say "set-up failed (part rc $bad)"; exit 4 ;; esac
  touch "$T/setup.ok"; say "set-up done"
else
  say "set-up was done before; its check lines:"
  for n in $PARTS; do tail -n 1 "$T/setup/log.$n" 2> /dev/null | cut -c1-300 | sed "s/^/[setup] /"; done
fi

# ---- 2. the piece loop
fw() { ls "$OUT" 2> /dev/null | grep -c "^$1-fwd-[0-9][0-9]*\.json$"; }
frames() { ls "$OUT/frames" 2> /dev/null | grep -c '^[0-9][0-9]*\.png$'; }
saved() { echo "forwards saved p1 $(fw p1)/8 p2 $(fw p2)/3"; }
newfwd() {  # one log line for each forward kept since the last look, with its seconds from the driver's own record
  local f p n s
  for f in $(ls "$OUT" 2> /dev/null | grep -E '^p[12]-fwd-[0-9]+\.json$' | sort -t- -k1,1 -k3,3n); do
    grep -qx "$f" "$OUT/fwd.logged" 2> /dev/null && continue
    p=${f%%-*}; n=${f#*-fwd-}; n=${n%.json}
    s=$(tr -d '\n' < "$OUT/$f" | sed -n 's/.*"seconds": *\([0-9.]*\).*/\1/p')
    say "forward $p $((n + 1))/$([ "$p" = p1 ] && echo 8 || echo 3): ${s:-?} s ($f)"
    echo "$f" >> "$OUT/fwd.logged"
  done
}
if [ -e "$OUT/done.json" ] && [ "$(frames)" = "$NF" ]; then say "the clip is done already: $NF frames in $OUT/frames"; exit 0; fi
[ ! -e "$T/STOP-NOW" ] && [ ! -e "$T/STOP" ] || { say "a stop file is there ($(head -c 150 "$T/STOP" "$T/STOP-NOW" 2> /dev/null | tr '\n' ' ')): not started; $(saved)"; exit 75; }
avail=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
[ "$avail" -ge "$NEED_GB" ] || { say "$avail GB of memory available, $NEED_GB needed: not started"; exit 6; }
if [ "$WATCHDOG" = 1 ]; then setsid nohup bash "$T/bin/watchdog1495.sh" $$ > "$OUT/watchdog.log" 2>&1 < /dev/null & fi
EXTRA=; [ "$SPLIT" = 1 ] && EXTRA=--split-attn
hard=0; cp=
stopkid() { [ -n "$cp" ] && grep -q "$DRV" "/proc/$cp/cmdline" 2> /dev/null && kill -TERM "$cp" 2> /dev/null; }
trap 'hard=1; stopkid' TERM INT
spent=$(head -n 1 "$OUT/spent" 2> /dev/null | tr -dc 0-9); spent=${spent:-0}
maxp=16; [ "$SLICE" = 0 ] || maxp=200
touch "$OUT/run.log"; newfwd; say "render: $(saved), $spent s of $LIMIT_S s used, $avail GB of memory available"
i=0
while :; do
  [ $hard = 0 ] && [ ! -e "$T/STOP-NOW" ] || { say "stopped at once before piece $((i + 1)); $(saved)"; exit 76; }
  [ ! -e "$T/STOP" ] || { say "stop file ($(head -c 150 "$T/STOP" | tr '\n' ' ')): stopped between pieces, state saved; $(saved)"; exit 75; }
  [ "$spent" -lt "$LIMIT_S" ] || { say "$spent s of driver time used, the limit is $LIMIT_S s: stopped, state saved; $(saved)"; exit 77; }
  [ $i -lt $maxp ] || { say "$i pieces in this job and still not done: stopped; $(saved)"; exit 8; }
  i=$((i + 1)); t0=$(date +%s); dl=0; [ "$SLICE" = 0 ] || dl=$((t0 + SLICE))
  mark=$(wc -l < "$OUT/run.log" 2> /dev/null); mark=${mark:-0}
  (cd "$T/tmp" && exec nice -n 19 ionice -c 3 taskset -c "$CPUS" env -i HOME="$T/home" PATH=/usr/bin:/bin LANG=C.UTF-8 \
    OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" REF1495_DEADLINE="$dl" \
    "$PY" -I -B "$DRV" --comfy "$T/comfyui" --up-code "$T/code/t1094" --out "$OUT" \
    --unet "$M/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors" --te "$M/qwen3vl_32b_minimax_h3_bf16.safetensors" \
    --vae "$M/minimax_h3_video_vae_fp16.safetensors" --audio-vae "$M/minimax_h3_audio_vae_fp32.safetensors" \
    --up-weights "$M/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors" \
    --prompt-file "$T/in/ex4-prompt.txt" --image "$T/in/first.jpg" --arm "$ARM" --threads "$THREADS" --decode-p1 \
    --max-forwards 1 $EXTRA) >> "$OUT/run.log" 2>&1 < /dev/null &
  cp=$!; echo $cp > "$OUT/py.pid"
  # STOP-NOW: TERM to the driver process started just above (its pid, and only while its command line names the driver)
  (while kill -0 "$cp" 2> /dev/null; do sleep "$POLL"; [ -e "$T/STOP-NOW" ] && { stopkid; exit 0; }; done) > /dev/null 2>&1 &
  wp=$!
  wait "$cp"; rc=$?
  while [ $rc -gt 128 ] && kill -0 "$cp" 2> /dev/null; do wait "$cp"; rc=$?; done
  wait "$wp" 2> /dev/null
  t1=$(date +%s); spent=$((spent + t1 - t0)); echo "$spent" > "$OUT/spent"
  newfwd
  say "piece $i rc $rc in $((t1 - t0)) s; $(saved); $(tail -n 1 "$OUT/run.log" 2> /dev/null | cut -c1-200)"
  case $rc in
    0) break ;;
    7 | 8) ;;
    *)
      if [ $hard = 1 ] || [ -e "$T/STOP-NOW" ]; then say "stopped at once: the forward under way is lost; $(saved)"; exit 76; fi
      say "the driver failed (rc $rc); first error line: $(tail -n +$((mark + 1)) "$OUT/run.log" | grep -m 1 -E 'Traceback|Error|error|Killed|refus' | cut -c1-300)"
      exit 8 ;;
  esac
done
if [ -e "$OUT/done.json" ] && [ "$(frames)" = "$NF" ]; then say "DONE: $NF frames in $OUT/frames; $(saved); $spent s of driver time"; exit 0; fi
say "the driver ended with rc 0 but done.json or the frames are missing: $(frames) of $NF frames"; exit 9
