#!/bin/bash
# jobfold1770.sh: task 1770's CPU fold check (rule line of 2026-12-13 09:42 PST in tt-project/t1740/RULE.txt). The
# authors' code (the official Diffusers MiniMax-H3 pipeline in fp32, ref1770.py arm r3 = task 1420's ref1420.py plus
# --fold-device) with the LightX2V v1.3 adapter folded into the weights the device's way (fp32 add, one stochastic
# rounding to bf16, the tree's own routine and seed) instead of running unmerged through PEFT: hedgehog ex4 start
# picture, seed 44, 107 frames (4.4 s), 1344x768, the start noise and the text conditioning of task 1740's fp32 render
# on yyz2-c31u02 (its text-state.pt is staged, so no text encoder is fetched or loaded).
# Host CPUs of yyz2-d26u08 only: no chip access, nice 19, 24 threads on cores 8-31 and their siblings. It writes only
# under /mnt/raid/smarton/fasth3-t1770fold. The venv is built here (task 1659's way) and the H3 parts and the adapter
# are fetched from the public Hugging Face repos with no token (empty HOME and HF_HOME, implicit token off) and
# checked against the project host's sha256 lists. One render a host: it waits while another FastH3 render or a busy
# python of this user runs here, and for memory. It signals no process but its own render: `touch stop` in our folder
# ends it; a relaunch goes on from the last forward kept. Exits: 0 done (out/DONE) or a second copy that left, 75 stop
# file, other: an error. State in ./state, log job.log. Started detached from our bin/ by gofold1770.sh.
set -u
T=$(cd "$(dirname "$0")/.." && pwd)
case $T in /mnt/raid/smarton/fasth3-t1770fold) ;; *) echo "jobfold1770: wrong folder $T"; exit 2 ;; esac
[ "$(hostname -s)" = bh-glx-803-d26u08 ] || { echo "jobfold1770: wrong host $(hostname -s)"; exit 2; }
CPUS=${CPUS:-8-31,40-63}; THREADS=${THREADS:-24}; NEED_GB=${NEED_GB:-240}; FLOOR_GB=${FLOOR_GB:-40}
LX=minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
PARTS="audio_scheduler audio_vae processor scheduler tokenizer transformer vae"
cd "$T" || exit 2
mkdir -p out home hf-home dl lx empty model
exec >> job.log 2>&1 < /dev/null
say() { echo "[jobfold1770 $(date -u +%FT%TZ)] $*"; }
st() { echo "$1" > state.tmp && mv state.tmp state; }
end() { st "$2"; say "$3"; exit "$1"; }
exec 9> job.lock
flock -n 9 || { say "another jobfold1770 holds job.lock: this one leaves"; exit 0; }
echo $$ > job.pid
[ -e out/DONE ] && end 0 done "the render is kept already (out/DONE)"
sha256sum -c --quiet MANIFEST.sha256 > manifest.log 2>&1 || end 3 "failed (a staged file differs)" "STOP: a staged file differs from MANIFEST.sha256: $(head -n 1 manifest.log | cut -c1-120)"
stopped() { [ -e stop ] && end 75 "failed (paused by the stop file; a relaunch goes on)" "the stop file is here: leaving"; }

if [ ! -e venv.ok ]; then
  st venv; stopped
  UV=/usr/local/bin/uv; rm -rf venv
  if [ -x $UV ]; then
    nice -n 19 env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 UV_CACHE_DIR=$T/uv-cache UV_PYTHON_INSTALL_DIR=$T/uv-python \
      $UV venv --python /usr/bin/python3.10 $T/venv > venv.log 2>&1 \
    && nice -n 19 env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 UV_CACHE_DIR=$T/uv-cache UV_PYTHON_INSTALL_DIR=$T/uv-python \
      $UV pip install --python $T/venv/bin/python --no-deps --index-strategy unsafe-best-match \
      --extra-index-url https://download.pytorch.org/whl/cpu -r $T/bin/requirements-ref.txt >> venv.log 2>&1 \
    || end 4 "failed (venv build)" "STOP: the venv build (uv) failed: $(tail -n 2 venv.log | tr '\n' ' ' | cut -c1-240)"
  else
    nice -n 19 /usr/bin/python3.10 -m venv $T/venv > venv.log 2>&1 \
    && nice -n 19 env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 PIP_CACHE_DIR=$T/pip-cache $T/venv/bin/pip install -q --no-deps \
      --extra-index-url https://download.pytorch.org/whl/cpu -r $T/bin/requirements-ref.txt >> venv.log 2>&1 \
    || end 4 "failed (venv build)" "STOP: no uv here and the venv build with python3.10 -m venv failed: $(tail -n 2 venv.log | tr '\n' ' ' | cut -c1-240)"
  fi
  touch venv.ok; say "venv built"
fi
PY=$T/venv/bin/python

H="env -i PATH=/usr/bin:/bin HOME=$T/home HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 LANG=C.UTF-8"
if [ ! -e lx.ok ]; then
  st fetching
  ok=0; for try in 1 2 3 4 5; do
    stopped
    nice -n 19 $H $PY -I -B $T/venv/bin/hf download lightx2v/Minimax-h3-Turbo $LX --local-dir $T/lx > fetch-lx.log 2>&1 && { ok=1; break; }
    say "adapter: fetch try $try failed: $(tail -n 1 fetch-lx.log | cut -c1-160)"; sleep 30
  done
  [ $ok = 1 ] && (cd lx && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.lx) > hash-lx.log 2>&1 \
    || end 5 "failed (adapter fetch)" "STOP: the LightX2V adapter could not be fetched or differs from the list"
  touch lx.ok; say "adapter $LX fetched, equal to the list"
fi
if [ ! -e parts.ok ]; then  # about 73 GB (transformer 62, vae 10); 150 GB of the disk must be free first
  [ "$(df -BG --output=avail $T | tail -n 1 | tr -dc 0-9)" -ge 150 ] || end 6 "failed (disk)" "STOP: under 150 GB free on the disk of $T: no fetch"
  st fetching; say "fetching $PARTS and model_index.json of MiniMaxAI/MiniMax-H3 (no token)"
  inc=(); for c in $PARTS; do inc+=(--include "$c/*"); done
  ok=0; for try in 1 2 3 4 5; do
    stopped
    nice -n 19 $H $PY -I -B $T/venv/bin/hf download MiniMaxAI/MiniMax-H3 "${inc[@]}" --include model_index.json --local-dir $T/dl > fetch-parts.log 2>&1 && { ok=1; break; }
    say "parts: fetch try $try failed: $(tail -n 1 fetch-parts.log | cut -c1-160)"; sleep 30
  done
  [ $ok = 1 ] && (cd dl && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.parts) > hash-parts.log 2>&1 \
    || end 5 "failed (parts fetch)" "STOP: the H3 parts could not be fetched or differ from the list: $(tail -n 1 hash-parts.log 2> /dev/null | cut -c1-120)"
  touch parts.ok; say "parts fetched, all $(grep -c . bin/SHA256SUMS.parts) files equal the list"
fi
for c in $PARTS model_index.json; do ln -sfn $T/dl/$c model/$c; done
cp bin/modular_model_index.json model/modular_model_index.json
[ -e out/text-state.pt ] || cp in/text-state.pt out/text-state.pt  # the fp32 render's conditioning (in MANIFEST.sha256)

ticks() {  # CPU ticks (user + system, all threads) of pid $1
  local s; s=$( { cat /proc/$1/stat; } 2> /dev/null) || return 1
  s=${s##*) }; set -- $s; [ $# -ge 13 ] || return 1; echo $(( ${12} + ${13} ))
}
other() {  # prints why and returns 0 when another FastH3 render, or a busy python of this user, runs on this host
  local f p u c d hz me t0 t1; local -A a=()
  for f in /mnt/raid/smarton/fasth3-{t,ref}[0-9]*/{,*/,*/*/}{pid,py.pid}; do
    case $f in $T/*) continue ;; esac
    [ -f "$f" ] || continue
    p=$( { tr -dc 0-9 < "$f"; } 2> /dev/null | cut -c1-9); [ -n "$p" ] && [ -r /proc/$p/cmdline ] || continue
    c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
    case $c in *fasth3*|*ref1[0-9][0-9][0-9]*) echo "pid $p of $f is alive"; return 0 ;; esac
  done
  me=$(id -u); hz=$(getconf CLK_TCK 2> /dev/null || echo 100); t0=$(date +%s)
  while read -r p u c; do
    case $c in *python*) ;; *) continue ;; esac
    case $c in *"$T/"*) continue ;; esac
    case $c in
      *python*/mnt/raid/smarton/fasth3-t[0-9]*|*python*/mnt/raid/smarton/fasth3-ref[0-9]*|*/mnt/raid/smarton/fasth3-t[0-9]*python*|*/mnt/raid/smarton/fasth3-ref[0-9]*python*|*python*ref1[0-9][0-9][0-9].py*)
        echo "render pid $p: ${c:0:110}"; return 0 ;;
    esac
    [ "$u" = "$me" ] && d=$(ticks $p) && a[$p]=$d
  done < <(ps -eww -o pid=,uid=,args= 2> /dev/null)
  sleep 20
  t1=$(date +%s); [ $t1 -gt $t0 ] || return 1
  for p in "${!a[@]}"; do  # over 4 CPUs' worth between the two samples
    d=$(ticks $p) || continue
    [ $(( d - a[$p] )) -gt $(( 4 * hz * (t1 - t0) )) ] || continue
    c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
    echo "python pid $p of this user on $(( (d - a[$p]) / (hz * (t1 - t0)) )) CPUs: ${c:0:90}"; return 0
  done
  return 1
}

st waiting-render
clear=0; n=0; was=""
while :; do
  stopped
  t=$(date +%s); l5=$(awk '{print int($2)}' /proc/loadavg)
  avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if why=$(other); then clear=0; kind=render; why="another render: $why"
  elif [ "${avail:-0}" -lt "$NEED_GB" ]; then clear=0; kind=memory; why="$avail GB of memory available, under $NEED_GB"
  else
    clear=$((clear + 1)); kind=clear; why="clear, look $clear of 2"
    [ $clear -ge 2 ] && break
  fi
  { [ "$kind" != "$was" ] || [ $((n % 15)) = 0 ]; } && say "waiting: $why"
  was=$kind; n=$((n + 1))
  w=$(( 60 - ($(date +%s) - t) )); [ $w -gt 0 ] && sleep $w
done

stopped
say "start: LightX2V r3 with --fold-device, seed 44, 107 frames, 1344x768, fp32 arithmetic, $THREADS threads on CPUs $CPUS, $avail GB available, 5-minute load $l5"
st running
date +%s > render.start
nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $PY -I -B $T/bin/ref1770.py r3 --fold-device --out $T/out --prompt-file $T/in/ex4-prompt.txt \
  --hyperflow-src $T/empty --model $T/model --weights $T/lx/$LX --image $T/in/ex4-first.png --seed 44 --height 768 \
  --width 1344 --num-frames 107 --lift-min-duration --threads $THREADS --noise-dir $T/in/noise-s44 --lx-shift 6.0 \
  >> out/render.log 2>&1 &
child=$!
echo $child > out/pid; hostname -s > out/node
(  # the memory floor and the stop file end our own render only, by its pid
  while [ -d /proc/$child ]; do
    a=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
    if [ "${a:-999}" -lt "$FLOOR_GB" ]; then
      say "STOP: $a GB of memory available, under the floor of $FLOOR_GB: ending our render (pid $child)"; kill $child; break
    fi
    if [ -e stop ]; then say "the stop file is here: ending our render (pid $child)"; kill $child; break; fi
    sleep 20
  done
) &
wait $child; rc=$?
rm -f out/pid
[ -e stop ] && end 75 "failed (paused by the stop file; a relaunch goes on)" "ref1770.py left for the stop file"
if [ $rc = 0 ] && [ -e out/DONE ] && [ -e out/record.json ]; then
  echo $(( ($(date +%s) - $(cat render.start)) / 60 )) > out/render-minutes.txt
  (cd out && tar -cf frames.tar frames && sha256sum frames.tar final-latents.pt record.json > FILES.sha256)
  end 0 done "done: out/DONE, $(ls out/frames | wc -l) frames, $(cat out/render-minutes.txt) minutes of this launch's render, $(du -s --block-size=1M out/frames.tar | cut -f1) MB in frames.tar"
fi
[ $rc = 0 ] && rc=1
end $rc "failed (ref1770.py ended with $rc or left no out/DONE)" "STOP: ref1770.py ended with $rc: $(tail -n 2 out/render.log | tr '\n' ' ' | cut -c1-300)"
