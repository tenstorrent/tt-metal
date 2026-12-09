#!/bin/bash
# t1593, box side (yyz2-c21u08): the tt-metal build of one commit, compiled on the box itself, beside the copied build.
# CPU and disk only: opens no device, takes no device lock, no sudo. nice 19, idle io class, 8 jobs on CPUs 32-39
# (message id 3897; task 1542's render has 40-63): precompile_fw starts one compiler thread per CPU it may run on, so
# the CPU list is its cap. Sources: a shallow fetch of the commit from public GitHub with no login (HOME is the lane's
# own, no prompt). The build ends by itself: build_metal.sh is stopped after 150 min at the latest.
# Usage: build1593.sh start <40-hex commit> <12-hex key> | status <key> | check <key> <tree folder of the lane> | stop <key>
set -uo pipefail
T=/mnt/raid/smarton/fasth3-c21u08
MODE=${1:?start, status or check}
say() { echo "build1593 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
[ "$(hostname -s)" = bh-glx-803-c21u08 ] || { echo "build1593: this is $(hostname -s), not yyz2-c21u08"; exit 2; }
key() { [[ $1 =~ ^[0-9a-f]{12}$ ]] || { echo "key: 12 hex digits"; exit 2; }; }
LOW="nice -n 19 ionice -c 3 taskset -c 32-39"
case $MODE in
start)
  C=${2:?commit}; K=${3:?key}; key $K
  [[ $C =~ ^[0-9a-f]{40}$ ]] || { echo "commit: 40 hex digits"; exit 2; }
  J=$T/jobs/build-$K; mkdir -p $J || exit 3
  [ -e $T/DONE-build-$K ] && { echo "BUILD_DONE $(head -c 200 $T/DONE-build-$K)"; exit 0; }
  flock -n $J/lock true || { echo "BUILD_RUNNING already"; exit 0; }
  rm -f $J/rc
  setsid nohup $T/bin/build1593.sh _run $C $K >> $J/build.log 2>&1 < /dev/null &
  sleep 2
  flock -n $J/lock true && { echo "BUILD_FAILED at once: $(tail -n 1 $J/build.log | cut -c1-200)"; exit 1; }
  echo "BUILD_STARTED $K, log $J/build.log"
  ;;
_run)
  C=$2; K=$3; BD=$T/build-$K; J=$T/jobs/build-$K
  exec 8> $J/lock
  flock -n 8 || { say "another build of $K runs"; exit 75; }
  echo $$ > $J/pid
  fin() { echo $1 > $J/rc.new; mv $J/rc.new $J/rc; say "end rc $1: $2"; exit $1; }
  CLEAN=(env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 TMPDIR=$T/tmp GIT_TERMINAL_PROMPT=0
    GIT_LFS_SKIP_SMUDGE=1 GIT_CONFIG_NOSYSTEM=1 CCACHE_DIR=$T/cache/ccache CCACHE_BASEDIR=$BD
    CMAKE_BUILD_PARALLEL_LEVEL=8 MAKEFLAGS=-j8)
  say "start $C as $BD, load $(cut -d' ' -f1 /proc/loadavg)"
  mkdir -p $BD $T/home $T/tmp $T/cache/ccache || fin 3 "no folder"
  cd $BD || fin 3 "no folder"
  if [ ! -d .git ] || [ "$(git rev-parse -q --verify HEAD 2> /dev/null)" != $C ]; then
    [ -d .git ] || $LOW "${CLEAN[@]}" git init -q . || fin 4 "git init"
    $LOW "${CLEAN[@]}" git fetch -q --depth 1 https://github.com/tenstorrent/tt-metal.git $C || fin 4 "the fetch of $C"
    $LOW "${CLEAN[@]}" git checkout -q --detach FETCH_HEAD || fin 4 "the checkout"
  fi
  [ "$(git rev-parse HEAD)" = $C ] || fin 4 "HEAD is not $C"
  $LOW "${CLEAN[@]}" git submodule update --init --recursive --jobs 3 || fin 5 "the submodules"
  say "sources in, $(du -sh . 2> /dev/null | cut -f1); build_metal.sh starts"
  # in the background, so a TERM to this shell (stop mode) reaches the build: timeout passes it on to its children
  $LOW "${CLEAN[@]}" timeout -s TERM -k 30 9000 ./build_metal.sh --enable-ccache &
  BP=$!; trap 'kill -TERM $BP 2> /dev/null' TERM
  rc=0; while kill -0 $BP 2> /dev/null; do wait $BP; rc=$?; done
  trap - TERM
  [ $rc = 0 ] || fin 6 "build_metal.sh rc $rc"
  for f in build_Release/lib/libtt_metal.so build_Release/lib/_ttnncpp.so ttnn/ttnn/_ttnn.so; do
    [ -s $f ] || fin 7 "no $f after the build"
  done
  echo "$C compiled on yyz2-c21u08 at nice 19 with 8 jobs, ended $(TZ=America/Toronto date '+%Y-%m-%d %H:%M EST')" > $T/DONE-build-$K.new
  mv $T/DONE-build-$K.new $T/DONE-build-$K
  fin 0 "built, $(du -sh . 2> /dev/null | cut -f1)"
  ;;
status)
  K=${2:?key}; key $K; J=$T/jobs/build-$K; mkdir -p $J || exit 3
  if [ -e $T/DONE-build-$K ]; then echo "BUILD_DONE $(head -c 200 $T/DONE-build-$K)"
  elif ! flock -n $J/lock true; then echo "BUILD_RUNNING $(grep -aoE '^\[[0-9]+/[0-9]+\]' $J/build.log 2> /dev/null | tail -n 1) $(tail -n 1 $J/build.log 2> /dev/null | cut -c1-120)"
  elif [ -e $J/rc ]; then echo "BUILD_FAILED rc=$(cat $J/rc): $(grep -aE 'build1593 .*end rc' $J/build.log | tail -n 1 | cut -c1-200)"
  else echo "BUILD_NONE"; fi
  ;;
check)
  # the import check of a build with a staged tree: CPU only, the chips hidden
  K=${2:?key}; key $K; W=$T/${3:?tree folder}; B=$T/build-$K
  [[ ${W##*/} =~ ^tree-[0-9a-f]{12}$ ]] && [ -s $W/COMMIT ] || { echo "check: no staged tree $W"; exit 3; }
  [ -e $T/DONE-build-$K ] || { echo "check: no finished build $B"; exit 3; }
  mkdir -p $T/tmp/check-$K/jit
  $LOW env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 TT_VISIBLE_DEVICES= \
    W=$W B=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/tmp/check-$K/jit \
    $T/venv/bin/python -I -B $T/bin/imp.py > $T/tmp/check-$K/imp.log 2>&1
  rc=$?; grep -a IMPORT_OK $T/tmp/check-$K/imp.log | cut -c1-200 || tail -n 12 $T/tmp/check-$K/imp.log | cut -c1-240
  [ $rc = 0 ] && grep -aq IMPORT_OK $T/tmp/check-$K/imp.log && touch $T/DONE-check-$K
  exit $rc
  ;;
stop)
  # ends this script's own running build, by its pid (the ledger entry's undo); nothing else is signalled
  K=${2:?key}; key $K; J=$T/jobs/build-$K
  [ -e $J/lock ] || { echo "BUILD_NONE"; exit 0; }
  flock -n $J/lock true && { echo "BUILD_NOT_RUNNING"; exit 0; }
  p=$(cat $J/pid 2> /dev/null); [[ $p =~ ^[0-9]+$ ]] || { echo "stop: no pid on record"; exit 3; }
  tr '\0' ' ' < /proc/$p/cmdline 2> /dev/null | grep -q "build1593.sh _run .* $K" || { echo "stop: pid $p is not the build of $K"; exit 3; }
  kill -TERM $p; echo "BUILD_STOP sent to pid $p"
  ;;
*) echo "start, status, check or stop"; exit 2 ;;
esac
