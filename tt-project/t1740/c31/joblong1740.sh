#!/bin/bash
# job1740.sh: task 1740's CPU reference of LightX2V (4 forwards) made with the authors' code (the official Diffusers
# MiniMax-H3 pipeline in fp32, the adapter unmerged through PEFT: task 1420's ref1420.py, arm r3) on the host CPUs of
# yyz2-c31u02: hedgehog ex4 start picture, seed 44, $NF frames (env NF), 1344x768, from the start noise of our tree's
# own call (noise1420.py at that length, in/noise-n$NF-s44). Started detached as `env NF=<n> bash joblong1740.sh` by golong1740.sh. Made from job1740.sh; out, state and log carry the length.
# It writes only under /mnt/raid/smarton/fasth3-t1740. Task 1659's folder (venv and the H3 parts it fetched) is read
# through links and never written. What that folder lacks is fetched here from the public Hugging Face repos with no
# token (empty HOME and HF_HOME, implicit token off), as task 1659's job did, and checked against the project host's
# sha256 lists: the fl2va transformer (62 GB, MiniMaxAI/MiniMax-H3) and the fl2v v1.3 adapter (lightx2v/Minimax-h3-Turbo).
# nice 19, CPUs 40-63, 24 threads, no chip access. One render a host: it waits while another FastH3 render or a busy
# python of this user runs here, for memory, and for the 5-minute load (jobref1678.sh's gate). It signals no process but
# its own render: `touch stop` in our folder ends it; a relaunch goes on from the last forward kept (ref1420.py).
# Exits: 0 done ($O/DONE) or a second copy that left, 75 stop file, other: an error. State in ./state, log job-$O.log.
set -u
T=$(cd "$(dirname "$0")/.." && pwd)
case $T in /mnt/raid/smarton/fasth3-t1740) ;; *) echo "job1740: wrong folder $T"; exit 2 ;; esac
[ "$(hostname -s)" = bh-glx-803-c31u02 ] || { echo "job1740: wrong host $(hostname -s)"; exit 2; }
S=/mnt/raid/smarton/fasth3-t1659/cpubf16  # task 1659's: read only
NF=${NF:?frames}; O=out-n$NF; CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}; NEED_GB=${NEED_GB:-240}; LOAD_MAX=${LOAD_MAX:-64}; GATE_S=${GATE_S:-2700}
FLOOR_GB=${FLOOR_GB:-40}
LX=minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
PARTS="audio_scheduler audio_vae processor scheduler text_encoder tokenizer vae model_index.json"
cd "$T" || exit 2
mkdir -p $O home hf-home dl lx empty model lnk
exec >> job-$O.log 2>&1 < /dev/null
say() { echo "[joblong1740 n$NF $(date -u +%FT%TZ)] $*"; }
st() { echo "$1" > state-$O.tmp && mv state-$O.tmp state-$O; }
end() { st "$2"; say "$3"; exit "$1"; }
exec 9> job.lock
flock -n 9 || { say "another job1740 holds job.lock: this one leaves"; exit 0; }
echo $$ > job.pid
[ -e $O/DONE ] && end 0 done "the render is kept already ($O/DONE)"
sha256sum -c --quiet MANIFEST.sha256 > manifest.log 2>&1 || end 3 "failed (a staged file differs)" "STOP: a staged file differs from MANIFEST.sha256: $(head -n 1 manifest.log | cut -c1-120)"
for f in venv/bin/python venv/bin/hf $(for c in $PARTS; do echo dl-minimax-h3/$c; done); do
  [ -e $S/$f ] || end 3 "failed (task 1659's $f is not there)" "STOP: $S/$f is missing"
done
stopped() { [ -e stop ] && end 75 "failed (paused by the stop file; a relaunch goes on)" "the stop file is here: leaving"; }

# task 1659's venv by a link of ours, so that the python command line names our folder only
ln -sfn $S/venv lnk/venv
PY=$T/lnk/venv/bin/python
if [ "$($PY -I -B -c 'import sys; print(sys.prefix)' 2> /dev/null)" != "$T/lnk/venv" ]; then
  say "WARNING: the venv does not run through our link: python is called by task 1659's path"
  PY=$S/venv/bin/python
fi

H="env -i PATH=/usr/bin:/bin HOME=$T/home HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 LANG=C.UTF-8"
if [ ! -e tr.ok ]; then  # 62 GB; 150 GB of the disk must be free first
  [ "$(df -BG --output=avail $T | tail -n 1 | tr -dc 0-9)" -ge 150 ] || end 6 "failed (disk)" "STOP: under 150 GB free on the disk of $T: no fetch"
  st fetching; say "fetching transformer/ of MiniMaxAI/MiniMax-H3 (no token)"
  ok=0; for try in 1 2 3 4 5; do
    stopped
    nice -n 19 $H $PY -I -B $S/venv/bin/hf download MiniMaxAI/MiniMax-H3 --include "transformer/*" --local-dir $T/dl > fetch-tr.log 2>&1 && { ok=1; break; }
    say "transformer: fetch try $try failed: $(tail -n 1 fetch-tr.log | cut -c1-160)"; sleep 30
  done
  [ $ok = 1 ] && (cd dl && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.transformer) > hash-tr.log 2>&1 \
    || end 5 "failed (transformer fetch)" "STOP: the transformer could not be fetched or differs from the list: $(tail -n 1 hash-tr.log 2> /dev/null | cut -c1-120)"
  touch tr.ok; say "transformer fetched, all $(grep -c . bin/SHA256SUMS.transformer) files equal the list"
fi
if [ ! -e lx.ok ]; then
  st fetching
  ok=0; for try in 1 2 3 4 5; do
    stopped
    nice -n 19 $H $PY -I -B $S/venv/bin/hf download lightx2v/Minimax-h3-Turbo $LX --local-dir $T/lx > fetch-lx.log 2>&1 && { ok=1; break; }
    say "adapter: fetch try $try failed: $(tail -n 1 fetch-lx.log | cut -c1-160)"; sleep 30
  done
  [ $ok = 1 ] && (cd lx && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.lx) > hash-lx.log 2>&1 \
    || end 5 "failed (adapter fetch)" "STOP: the LightX2V adapter could not be fetched or differs from the list"
  touch lx.ok; say "adapter $LX fetched, equal to the list"
fi
for c in $PARTS; do ln -sfn $S/dl-minimax-h3/$c model/$c; done
ln -sfn $T/dl/transformer model/transformer
cp bin/modular_model_index.json model/modular_model_index.json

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
    case $c in *pytest*|*fasth3-score*) continue ;; esac  # a check suite or a scoring clip is not a render: only the load gate counts it (08:20 PST 12-13; a check suite of another project held the start)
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
clear=0; n=0; tl=0; was=""
while :; do
  stopped
  t=$(date +%s); l5=$(awk '{print int($2)}' /proc/loadavg)
  avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if why=$(other); then clear=0; tl=0; kind=render; why="another render: $why"
  elif [ "${avail:-0}" -lt "$NEED_GB" ]; then clear=0; kind=memory; why="$avail GB of memory available, under $NEED_GB"
  elif [ "$l5" -gt "$LOAD_MAX" ] && { [ $tl = 0 ] && tl=$t; [ $(( t - tl )) -lt "$GATE_S" ]; }; then
    clear=0; kind=load; why="the 5-minute load is $l5, over $LOAD_MAX (at most $GATE_S s of this wait)"
  else
    clear=$((clear + 1)); kind=clear; why="clear, look $clear of 2"
    [ $clear -ge 2 ] && break
  fi
  { [ "$kind" != "$was" ] || [ $((n % 15)) = 0 ]; } && say "waiting: $why"
  was=$kind; n=$((n + 1))
  w=$(( 60 - ($(date +%s) - t) )); [ $w -gt 0 ] && sleep $w
done
[ "$l5" -gt "$LOAD_MAX" ] && say "the 5-minute load is still $l5 (over $LOAD_MAX) after $GATE_S s: starting at nice 19 all the same"

stopped
say "start: LightX2V r3, seed 44, $NF frames, 1344x768, fp32, $THREADS threads on CPUs $CPUS, $avail GB available, 5-minute load $l5"
st running
nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $PY -I -B $T/bin/ref1420.py r3 --out $T/$O --prompt-file $T/in/ex4-prompt.txt \
  --hyperflow-src $T/empty --model $T/model --weights $T/lx/$LX --image $T/in/ex4-first.png --seed 44 --height 768 \
  --width 1344 --num-frames $NF --lift-min-duration --threads $THREADS --noise-dir $T/in/noise-n$NF-s44 --lx-shift 6.0 \
  > $O/render.log 2>&1 &
child=$!
echo $child > $O/pid; hostname -s > $O/node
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
rm -f $O/pid
[ -e stop ] && end 75 "failed (paused by the stop file; a relaunch goes on)" "ref1420.py left for the stop file"
if [ $rc = 0 ] && [ -e $O/DONE ] && [ -e $O/record.json ]; then
  (cd $O && tar -cf frames.tar frames && sha256sum frames.tar final-latents.pt record.json > FILES.sha256)
  end 0 done "done: $O/DONE, $(ls $O/frames | wc -l) frames, $(du -s --block-size=1M $O/frames.tar | cut -f1) MB in frames.tar"
fi
[ $rc = 0 ] && rc=1
end $rc "failed (ref1420.py ended with $rc or left no $O/DONE)" "STOP: ref1420.py ended with $rc: $(tail -n 2 $O/render.log | tr '\n' ' ' | cut -c1-300)"
