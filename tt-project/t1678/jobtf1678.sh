#!/bin/bash
# jobtf1678.sh: task 1678's "same input" check on yyz2-c31u02 (bh-glx-803-c31u02), CPU only, no device.
# The authors' code (ref1678.py, fp32) goes on after block K from the DEVICE's own output of block K (arm S), so the
# device's later blocks can be read against the authors' blocks on the same input (mktf1678.py makes the folder,
# cmptf1678.py writes the table tf1678.txt). Stages "K:LAST": 36:49 (blocks 37-49 and the velocity), then 24:36.
# One launch, one pass of the gate that keeps one FastH3 render on this host (jobref1678.sh's, unchanged); nice 19 on
# CPUs 40-63. Log jobtf.log, state state-tf, exit code tf.rc. A relaunch goes on (the stop file ends it with 75).
T=$(cd "$(dirname "$0")/.." && pwd)
case $T in /mnt/raid/smarton/fasth3-t1678) ;; *) echo "jobtf1678: wrong folder $T"; exit 2 ;; esac
[ "$(hostname -s)" = bh-glx-803-c31u02 ] || { echo "jobtf1678: wrong host $(hostname -s)"; exit 2; }
S=/mnt/raid/smarton/fasth3-t1659/cpubf16  # task 1659's: read only
CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}; NEED_GB=${NEED_GB:-240}; LOAD_MAX=${LOAD_MAX:-64}; GATE_S=${GATE_S:-2700}
CAP_GB=${CAP_GB:-220}; STAGES=${STAGES:-"36:49 24:36"}
cd "$T" || exit 2  # relative paths from here on: while it waits, no process of ours names a FastH3 folder
mkdir -p home lnk
exec >> jobtf.log 2>&1 < /dev/null
say() { echo "[jobtf1678 $(date -u +%FT%TZ)] $*"; }
st() { echo "$1" > state-tf.tmp && mv state-tf.tmp state-tf; }
end() { st "$2"; say "$3"; echo "$1" > tf.rc.tmp && mv tf.rc.tmp tf.rc; exit "$1"; }
exec 9> job.lock
flock -n 9 || { say "another job of task 1678 holds job.lock: this one leaves"; exit 0; }
echo $$ > job.pid
[ -e ref/DONE ] || end 3 "failed (the reference is not complete)" "STOP: ref/DONE is missing"
for f in venv/bin/python model/modular_model_index.json weights.safetensors in/ex4-prompt.txt in/anchor-first.png \
  in/anchor-last.png in/arm.json in/text-state.pt; do
  [ -e $S/$f ] || end 3 "failed (task 1659's $f is not there)" "STOP: $S/$f is missing"
done
for f in bin/anchor1542.py bin/ref1678.py bin/mktf1678.py bin/cmptf1678.py bin/cmpblk1678.py dev/arm-S/meta.json; do
  [ -e $f ] || end 3 "failed (no $f)" "STOP: $f is missing"
done
for sp in $STAGES; do
  K=${sp%%:*}
  [ -e tf$K/READY ] || [ -e devF/arm-S/F$K.npy ] || end 3 "failed (no devF/arm-S/F$K.npy)" "STOP: the device's F$K.npy is missing"
done
stopped() { [ -e stop ] && end 75 "failed (paused by the stop file; a relaunch goes on)" "the stop file is here: leaving"; }

ticks() {  # CPU ticks (user + system, all threads) of pid $1
  local s; s=$( { cat /proc/$1/stat; } 2> /dev/null) || return 1
  s=${s##*) }; set -- $s; [ $# -ge 13 ] || return 1; echo $(( ${12} + ${13} ))
}
other() {  # prints why and returns 0 when another FastH3 render, or a busy python of this user, runs on this host
  local f p u c d hz me t0 t1; local -A a=()
  # 1. pid files the other FastH3 tasks keep (1495: out-<arm>/pid and py.pid; 1659: <out>/pid)
  for f in /mnt/raid/smarton/fasth3-{t,ref}[0-9]*/{,*/,*/*/}{pid,py.pid}; do
    case $f in $T/*) continue ;; esac
    [ -f "$f" ] || continue
    p=$( { tr -dc 0-9 < "$f"; } 2> /dev/null | cut -c1-9); [ -n "$p" ] && [ -r /proc/$p/cmdline ] || continue
    c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
    case $c in *fasth3*|*ref1[0-9][0-9][0-9]*) echo "pid $p of $f is alive"; return 0 ;; esac
  done
  # 2. a python process from another FastH3 folder or of a reference script; 3. first CPU sample of this user's pythons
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

say "started (pid $$): stages $STAGES, CPUs $CPUS, $THREADS threads"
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

# task 1659's files by links of ours, so that the python command line names our folder only (its job and task 1495's
# look then see this render as another task's and wait)
L=$T/lnk
ln -sfn $S/venv lnk/venv; ln -sfn $S/model lnk/model; ln -sfn $S/weights.safetensors lnk/weights.safetensors
ln -sfn $S/in lnk/in; ln -sfn $S/bf16-lxr-fl-s44/forward00.pt lnk/forward00-bf16.pt
PY=$L/venv/bin/python
if [ "$($PY -I -B -c 'import sys; print(sys.prefix)' 2> /dev/null)" != "$L/venv" ]; then
  say "WARNING: the venv does not run through our link: python is called by task 1659's path"
  PY=$S/venv/bin/python
fi
run() { nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1 \
  GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $PY -I -B "${@:2}"; }

tfs=""
for sp in $STAGES; do
  K=${sp%%:*}; LAST=${sp##*:}; O=tf$K; B=$O/B$(printf %02d $LAST).npy
  if [ ! -e $O/DONE ]; then
    stopped
    if [ ! -e $O/READY ]; then
      st "running ($O: the device's output of block $K to fp32)"
      run 4 $T/bin/mktf1678.py --ref $T/ref --dev $T/dev/arm-S --devf $T/devF/arm-S --out $T/$O --block $K; rc=$?
      [ $rc = 0 ] || end 4 "failed (mktf1678.py for block $K ended with $rc)" "STOP: mktf1678.py for block $K ended with $rc"
      date -u +%FT%TZ > $O/READY
    fi
    extra=""; [ $LAST -lt 49 ] && extra="--last-block $LAST"
    rm -f $O/status.txt
    avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
    say "start $O: the authors' blocks $((K + 1))-$LAST in fp32 from the device's output of block $K, $THREADS threads, $avail GB available"
    st "running ($O: blocks $((K + 1))-$LAST from the device's output of block $K)"
    run $THREADS $T/bin/ref1678.py --out $T/$O \
      --prompt-file $L/in/ex4-prompt.txt --model $L/model --weights $L/weights.safetensors --text-state $L/in/text-state.pt \
      --first $L/in/anchor-first.png --last $L/in/anchor-last.png --arm-json $L/in/arm.json --layout-sha 38d19be774ddf5cd \
      --vcheck $T/in/forward00-fp32.pt --bcheck $L/forward00-bf16.pt --seed 44 --height 768 --width 1344 --num-frames 243 \
      --threads $THREADS --cap-gb $CAP_GB --stop-file $T/stop --must-resume $K $extra &
    child=$!
    echo $child > $O/pid; hostname -s > $O/node
    wait $child; rc=$?
    rm -f $O/pid
    [ $rc = 75 ] && end 75 "failed (paused by the stop file; a relaunch goes on)" "ref1678.py left for the stop file in $O"
    if [ $rc = 0 ] && [ -f $B ] && [ ! -L $B ]; then
      date -u +%FT%TZ > $O/DONE
      say "$O kept: blocks $((K + 1))-$LAST"
    else
      [ $rc = 0 ] && rc=5
      end $rc "failed (ref1678.py ended with $rc in $O)" "STOP: ref1678.py ended with $rc in $O, or $B is not kept"
    fi
  fi
  tfs="$tfs --tf $K=$T/$O"
  st "running (table after $O)"
  if run 4 $T/bin/cmptf1678.py --ref $T/ref --dev $T/dev/arm-S $tfs --out $T/tf1678.json > tf1678.txt.tmp; then
    mv tf1678.txt.tmp tf1678.txt; say "tf1678.txt written after $O"
  else
    say "WARNING: cmptf1678.py failed after $O"
  fi
done
[ -s tf1678.txt ] || end 6 "failed (no table)" "STOP: the stages ended and tf1678.txt is not there"
end 0 done "the same-input check is done: tf1678.txt"
