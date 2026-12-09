#!/bin/bash
# jobbf16c31.sh [tag]: task 1659's bf16 forward 1 of arm lxr-fl (base H3 + LightX2V ref2v v1.0, references, seed 44) on
# the host CPUs of yyz2-c31u02: the authors' code with the transformer in their own bf16 mode, the same request and
# inputs as the fp32 reference of task 1542. The twin of bf16/jobbf16.sh for a host that has none of our files: it
# builds its own environment and fetches the H3 parts and the adapter from Hugging Face without a token, each checked
# against its sha256 list. Host CPUs only, nice 19, no chip access, no guard on chips (Quad's soak holds them here all
# day): an owner pauses it with an empty file $T/stop, and it leaves after its next saved state.
# Exits: 0 forward 1 kept (DONE), 75 left for a stop file, 76 not started now (memory, or another FastH3 render runs
# here: one render per host), other: an error.
set -u
T=$(cd "$(dirname "$0")/.." && pwd)
case $T in /mnt/raid/smarton/fasth3-t1659/cpubf16) ;; *) echo "jobbf16c31: wrong folder $T"; exit 2 ;; esac
OUT=$T/bf16-lxr-fl-s44; M=$T/dl-minimax-h3; W=$T/lx
CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}; NEED_GB=${NEED_GB:-200}; LOAD_MAX=${LOAD_MAX:-64}; GATE_S=${GATE_S:-2700}
LX=minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae text_encoder transformer_ref"
say() { echo "[jobbf16c31 $(date -u +%FT%TZ)] $*"; }
paused() { [ -e $T/stop ] && [ ! -s $T/stop ]; }
other() {  # 0 when another FastH3 render (a python process from another fasth3 task folder) runs on this host
  local p c
  for p in /proc/[0-9]*; do
    c=$( { tr '\0' ' ' < $p/cmdline; } 2> /dev/null) || continue
    case $c in *$T/*) continue ;; esac
    case $c in *python*/mnt/raid/smarton/fasth3-t[0-9]*|*python*/mnt/raid/smarton/fasth3-ref[0-9]*|*/mnt/raid/smarton/fasth3-t[0-9]*python*) return 0 ;; esac
  done
  return 1
}
mkdir -p $T/home $T/run $T/model $OUT; cd $T/run
[ -e $OUT/DONE ] && { say "forward 1 is kept already"; exit 0; }
if [ ! -e $T/setup.ok ]; then
  (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files do not match the manifest"; exit 3; }
  paused && { say "an owner's empty stop file is there: no set-up"; exit 75; }
  if [ ! -e $T/venv.ok ]; then
    UV=$(command -v uv || true); for u in $HOME/.local/bin/uv $HOME/.cargo/bin/uv; do [ -z "$UV" ] && [ -x $u ] && UV=$u; done
    export UV_CACHE_DIR=$T/uv-cache UV_PYTHON_INSTALL_DIR=$T/uv-python; rm -rf $T/venv
    if [ -n "$UV" ]; then
      PYV=3.10; [ -x /usr/bin/python3.10 ] && PYV=/usr/bin/python3.10
      nice -n 19 $UV venv --python $PYV $T/venv && nice -n 19 $UV pip install --python $T/venv/bin/python \
        --no-deps --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
        -r $T/bin/requirements-ref.txt || { say "STOP: the venv build (uv) failed"; exit 4; }
    else
      nice -n 19 /usr/bin/python3.10 -m venv $T/venv && PIP_CACHE_DIR=$T/pip-cache nice -n 19 $T/venv/bin/pip install -q \
        --no-deps --extra-index-url https://download.pytorch.org/whl/cpu \
        -r $T/bin/requirements-ref.txt || { say "STOP: no uv here and the venv build with python3.10 -m venv failed"; exit 4; }
    fi
    touch $T/venv.ok; say "venv built"
  fi
  H="env -i PATH=/usr/bin:/bin HOME=$T/home HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 LANG=C.UTF-8"
  if [ ! -e $T/h3.ok ]; then  # about 140 GB; 100 GB of the disk stays free
    [ "$(df -BG --output=avail $T | tail -n 1 | tr -dc 0-9)" -ge 250 ] || { say "STOP: under 250 GB free on the disk of $T: no fetch"; exit 6; }
    inc=(); for c in $PARTS; do inc+=(--include "$c/*"); done
    ok=0; for try in 1 2 3 4 5; do
      paused && { say "an owner's empty stop file is there: the fetch stops"; exit 75; }
      nice -n 19 $H $T/venv/bin/hf download MiniMaxAI/MiniMax-H3 "${inc[@]}" --include model_index.json --local-dir $M > $T/fetch-h3.log 2>&1 && { ok=1; break; }
      say "H3 parts: fetch try $try failed: $(tail -n 1 $T/fetch-h3.log | cut -c1-160)"; sleep 30
    done
    [ $ok = 1 ] && (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-parts) > $T/hash-h3.log 2>&1 \
      || { say "STOP: the H3 parts could not be fetched or differ from the list"; exit 5; }
    touch $T/h3.ok; say "H3 parts fetched, all $(grep -c . $T/bin/SHA256SUMS.h3-parts) files equal the list"
  fi
  if [ ! -e $T/lx.ok ]; then
    ok=0; for try in 1 2 3 4 5; do
      nice -n 19 $H $T/venv/bin/hf download lightx2v/Minimax-h3-Turbo $LX --local-dir $W > $T/fetch-lx.log 2>&1 && { ok=1; break; }
      say "adapter: fetch try $try failed: $(tail -n 1 $T/fetch-lx.log | cut -c1-160)"; sleep 30
    done
    [ $ok = 1 ] && (cd $W && nice -n 19 sha256sum -c --quiet $T/SHA256SUMS.lx) > $T/hash-lx.log 2>&1 \
      || { say "STOP: the LightX2V adapter could not be fetched or differs from the list"; exit 5; }
    touch $T/lx.ok; say "adapter fetched, equal to the list"
  fi
  for c in $PARTS model_index.json; do
    [ -e $M/$c ] || { say "STOP: no $c in $M"; exit 3; }
    ln -sfn $M/$c $T/model/$c
  done
  cp $T/bin/modular_model_index.json $T/model/
  ln -sfn $W/$LX $T/weights.safetensors
  # the text stage's state of the fp32 reference: the same text inputs, and no text encoder run here
  for f in text-state.pt text.json; do [ -e $OUT/$f ] || cp $T/in/$f $OUT/$f; done
  echo "venv=$T/venv model=$M weights=$W/$LX" > $T/setup.ok
  say "set-up done: $(cat $T/setup.ok)"
fi
[ "$(nproc --all)" -ge 32 ] || { say "STOP: under 32 CPUs"; exit 3; }
paused && { say "an owner's empty stop file is there: not starting"; exit 75; }
other && { say "another FastH3 render runs here: one render per host, not starting"; exit 76; }
# the start waits for a 5-minute load of at most $LOAD_MAX (Quad's check suites come in bursts here), at most $GATE_S s
t0=$(date +%s); n=0
while :; do
  l5=$(awk '{print int($2)}' /proc/loadavg)
  [ "$l5" -le "$LOAD_MAX" ] && break
  [ $(( $(date +%s) - t0 )) -ge "$GATE_S" ] && { say "the 5-minute load is still $l5 (over $LOAD_MAX) after $GATE_S s: starting at nice 19 all the same"; break; }
  paused && { say "an owner's empty stop file is there: not starting"; exit 75; }
  [ $((n % 10)) = 0 ] && say "waiting to start: the 5-minute load is $l5, over $LOAD_MAX"
  n=$((n + 1)); sleep 60
done
avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
[ "${avail:-0}" -ge "$NEED_GB" ] || { say "$avail GB of memory available, under $NEED_GB: not starting"; exit 76; }
[ -s $T/stop ] && rm -f $T/stop  # a leftover with text is not an owner's pause
paused && { say "an owner's empty stop file is there: not starting"; exit 75; }
echo $$ > $OUT/pid; hostname -s > $OUT/node
say "start: forward 1 in bf16, $THREADS threads on CPUs $CPUS, $avail GB available, 5-minute load $l5"
exec nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $T/venv/bin/python -I $T/bin/bf16ref1542.py --stage run --out $OUT \
  --prompt-file $T/in/ex4-prompt.txt --model $T/model --weights $T/weights.safetensors --seed 44 --height 768 --width 1344 \
  --num-frames 243 --first $T/in/anchor-first.png --last $T/in/anchor-last.png --arm-json $T/in/arm.json --threads $THREADS \
  --stop-file $T/stop --bf16 1 --stop-after-forward 1
