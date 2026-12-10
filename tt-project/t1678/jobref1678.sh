#!/bin/bash
# jobref1678.sh: task 1678's CPU reference (the authors' code, fp32, forward 1 of arm lxr-fl with a save per block:
# ref1678.py) on the host CPUs of yyz2-c31u02. Started detached from our bin/ as `bash jobref1678.sh` by
# chainref1678.sh. It writes only under /mnt/raid/smarton/fasth3-t1678; task 1659's folder (venv, model parts, adapter,
# inputs) is read through links in our lnk/ and never written. nice 19, CPUs 40-63, 24 threads, no chip access.
# Order (coordinator's update of 21:45 EST 12-09, after Quad's back note 6558de72a6cc0f93): this forward first, then
# task 1495's render (kept off this host by FastH3's hold file on the project host, which chainall1678.sh removes when
# this forward has ended). No start before GO_UTC (default 21:37 EST 12-09, when the box came back); then it waits while
# another FastH3 render or a busy python of this user runs here (one render per host), for memory, and for the
# 5-minute load as task 1659's job did. It signals no process: `touch stop` in our folder ends it (ref1678.py leaves
# after the block under way; a relaunch goes on from the last whole tensor kept).
# Exits: 0 done (ref/DONE) or a second copy that left, 75 stop file, other: an error. State in ./state, log jobref.log.
set -u
T=$(cd "$(dirname "$0")/.." && pwd)
case $T in /mnt/raid/smarton/fasth3-t1678) ;; *) echo "jobref1678: wrong folder $T"; exit 2 ;; esac
[ "$(hostname -s)" = bh-glx-803-c31u02 ] || { echo "jobref1678: wrong host $(hostname -s)"; exit 2; }
S=/mnt/raid/smarton/fasth3-t1659/cpubf16  # task 1659's: read only
CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}; NEED_GB=${NEED_GB:-240}; LOAD_MAX=${LOAD_MAX:-64}; GATE_S=${GATE_S:-2700}
HEAD_S=${HEAD_S:-0}; CAP_GB=${CAP_GB:-220}
GO=$(( $(date -u -d "${GO_UTC:-2026-12-10 02:37 UTC}" +%s) + HEAD_S ))
cd "$T" || exit 2  # relative paths from here on: while it waits, no process of ours names a FastH3 folder
mkdir -p ref home lnk in
exec >> jobref.log 2>&1 < /dev/null
say() { echo "[jobref1678 $(date -u +%FT%TZ)] $*"; }
st() { echo "$1" > state.tmp && mv state.tmp state; }
end() { st "$2"; say "$3"; exit "$1"; }
exec 9> job.lock
flock -n 9 || { say "another jobref1678 holds job.lock: this one leaves"; exit 0; }
echo $$ > job.pid
[ -e ref/DONE ] && end 0 done "forward 1 and its block files are kept already"
for f in venv/bin/python model/modular_model_index.json weights.safetensors in/ex4-prompt.txt in/anchor-first.png \
  in/anchor-last.png in/arm.json in/text-state.pt; do
  [ -e $S/$f ] || end 3 "failed (task 1659's $f is not there)" "STOP: $S/$f is missing"
done
[ -e bin/anchor1542.py ] || cp $S/bin/anchor1542.py bin/ || end 3 "failed (no anchor1542.py)" "STOP: no anchor1542.py"
[ -e bin/ref1678.py ] || end 3 "failed (no ref1678.py)" "STOP: bin/ref1678.py is missing"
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

say "started (pid $$): CPUs $CPUS, $THREADS threads; no start before $(date -u -d @$GO +%FT%TZ)"
st waiting-time
while [ "$(date +%s)" -lt "$GO" ]; do stopped; sleep 60; done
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
  say "WARNING: the venv does not run through our link: python is called by task 1659's path, and its job will not see this render as another task's"
  PY=$S/venv/bin/python
fi
stopped
rm -f ref/status.txt
say "start: forward 1 in fp32, $THREADS threads on CPUs $CPUS, $avail GB available, 5-minute load $l5"
st running
nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $PY -I -B $T/bin/ref1678.py --out $T/ref \
  --prompt-file $L/in/ex4-prompt.txt --model $L/model --weights $L/weights.safetensors --text-state $L/in/text-state.pt \
  --first $L/in/anchor-first.png --last $L/in/anchor-last.png --arm-json $L/in/arm.json --layout-sha 38d19be774ddf5cd \
  --vcheck $T/in/forward00-fp32.pt --bcheck $L/forward00-bf16.pt --seed 44 --height 768 --width 1344 --num-frames 243 \
  --threads $THREADS --cap-gb $CAP_GB --stop-file $T/stop &
child=$!
echo $child > ref/pid; hostname -s > ref/node
wait $child; rc=$?
rm -f ref/pid
if [ $rc = 0 ] && grep -q '"done": true' ref/meta.json 2> /dev/null; then
  date -u +%FT%TZ > ref/DONE
  end 0 done "forward 1 kept: ref/DONE written ($(du -s --block-size=1G ref | cut -f1) GB in ref/)"
fi
[ $rc = 75 ] && end 75 "failed (paused by the stop file; a relaunch goes on)" "ref1678.py left for the stop file"
end $rc "failed (ref1678.py ended with $rc)" "STOP: ref1678.py ended with $rc and meta.json does not say done"
