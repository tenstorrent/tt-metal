#!/bin/bash
# FastH3 task 1486, box side (yyz2-d35u08): a second tt-metal tree next to the 74d30a one, for the author's
# HyperFlow Flash branch: main 87a83b29395d source (public GitHub), blx04's built files of it, sfpi 8.4.0 and the
# author's Python tree 4bf18ea1f153. Host CPU only (4 CPUs, nice 10): no step opens a device, no token or key.
#   setup1486.sh all | src | bundle | sfpi | check | telem
# Each step leaves DONE-m<step> in $T and is skipped on a rerun; each runs under timeout (src 900 s, others 300 s).
# `all` stops at the first failure with `SETUP1486_FAIL <step>` and ends with `SETUP1486_OK`.
# It writes only: main-87a83b29395d, tree-4bf18ea1f153, dl-sfpi84, tasks/t1486, DONE-m* (never the 74d30a staging).
set -u
T=/mnt/raid/smarton/fasth3-dev1452
MAIN=87a83b29395dbb034cbc227508fc5d83e6b2232f
FLASH=4bf18ea1f1538661292cdb6167b1870b8fb50eb4
SFPI_URL=https://github.com/tenstorrent/sfpi/releases/download/8.4.0/sfpi_8.4.0_x86_64_debian.txz
SFPI_SHA=deb11c3fa4b09345fd284fc52479a5f537885211f57dc4c28f4dc5512f65ae47
BUNDLE_SHA=5ba70a1747234b2097bb98be81acc8e8719907a270d694be63c6c615c51d78fb
SUMS_SHA=97bb80d2ba3f8d9a13df4560498fe07c1b7d6b4f7e7dc3bced2d13aaf47c47d4
B=$T/main-${MAIN:0:12}; W=$T/tree-${FLASH:0:12}; K=$T/tasks/t1486; S=$T/ship1486; DL=$T/dl-sfpi84
SELF=$K/setup1486.sh
# CPUs 0,3,32,35: off the two weka cores (1, 2) and their siblings, and off the 4-31 a CPU render of ours may hold.
# The pin is put on each step's own process (see step), so everything a step starts has it.
PIN="taskset -c ${CPUS1452:-0,3,32,35} nice -n 10"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
# the python of the check: devices masked, no network, its kernel cache in our own folder
PYENV="$CLEAN TT_VISIBLE_DEVICES= W=$W B=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B HF_HUB_OFFLINE=1 TT_METAL_CACHE=$K/check/jit"
DEVPATHS='/dev/tenstorrent|/sys/bus/pci|/dev/hugepages|/proc/bus/pci'
say() { echo "setup1486 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*"; }
[ -d $T/home ] && [ -d $T/tmp ] && [ -x $T/venv/bin/python ] || { say "the lane folder $T is not as expected"; exit 1; }
cd $T || exit 1

src() {
  [ -e $T/DONE-msrc ] && return 0
  mkdir -p $B && cd $B || return 1
  [ -d .git ] || $CLEAN git init -q . || return 1
  $CLEAN git remote get-url origin > /dev/null 2>&1 || $CLEAN git remote add origin https://github.com/tenstorrent/tt-metal.git
  if [ "$($CLEAN git rev-parse -q --verify HEAD 2> /dev/null)" != $MAIN ]; then
    $CLEAN git fetch -q --depth 1 origin $MAIN || return 1
    $CLEAN git checkout -q --detach $MAIN || return 1
  fi
  [ "$($CLEAN git rev-parse HEAD)" = $MAIN ] || return 1
  $CLEAN git submodule update -q --init --depth 1 || $CLEAN git submodule update -q --init || return 1
  $CLEAN git submodule status | grep -v '^ ' && return 1
  if [ "$(cat $W/COMMIT 2> /dev/null)" != $FLASH ]; then
    [ ! -e $W ] || { say "src: $W is there without its COMMIT file"; return 1; }
    $CLEAN git cat-file -e $FLASH^{commit} 2> /dev/null || $CLEAN git fetch -q --depth 1 origin $FLASH || return 1
    rm -rf /mnt/raid/smarton/fasth3-dev1452/tree-4bf18ea1f153.part
    mkdir -p $W.part || return 1
    $CLEAN git archive $FLASH models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.part || return 1
    [ -s $W.part/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py ] || return 1
    echo $FLASH > $W.part/COMMIT
    mv $W.part $W || return 1
  fi
  touch $T/DONE-msrc
}

bundle() {
  [ -e $T/DONE-mbundle ] && return 0
  [ -e $T/DONE-msrc ] || return 1
  echo "$BUNDLE_SHA  $S/bundle.tar.xz" | sha256sum -c --quiet || { say "bundle: $S/bundle.tar.xz is not main 87a83b29395d's"; return 1; }
  cd $B || return 1
  tar -xJf $S/bundle.tar.xz || return 1
  [ -e build ] || ln -s build_Release build || return 1
  [ -s ttnn/ttnn/_ttnn.so ] && [ -s build_Release/lib/_ttnncpp.so ] && [ -s build_Release/lib/libtt_metal.so ] || return 1
  # every shared library the two python modules need must resolve from the tree, /opt/openmpi or the system
  LD_LIBRARY_PATH=$B/build_Release/lib ldd ttnn/ttnn/_ttnn.so build_Release/lib/libtt_metal.so > $K/ldd.txt 2>&1
  if grep -q 'not found' $K/ldd.txt; then grep 'not found' $K/ldd.txt | sort -u | head -5; return 1; fi
  touch $T/DONE-mbundle
}

sfpi() {
  [ -e $T/DONE-msfpi ] && return 0
  [ -e $T/DONE-mbundle ] || return 1
  echo "$SUMS_SHA  $S/SHA256SUMS.sfpi" | sha256sum -c --quiet || { say "sfpi: $S/SHA256SUMS.sfpi is not blx04's list"; return 1; }
  if [ ! -x $B/runtime/sfpi/compiler/bin/riscv-tt-elf-g++ ]; then
    [ ! -e $B/runtime/sfpi ] || { say "sfpi: $B/runtime/sfpi is there without its compiler"; return 1; }
    mkdir -p $DL && cd $DL || return 1
    [ -s sfpi.txz ] && echo "$SFPI_SHA  sfpi.txz" | sha256sum -c --quiet 2> /dev/null || \
      $CLEAN curl -fsSL --retry 3 -o sfpi.txz $SFPI_URL || return 1
    echo "$SFPI_SHA  sfpi.txz" | sha256sum -c --quiet || return 1
    rm -rf /mnt/raid/smarton/fasth3-dev1452/dl-sfpi84/x
    mkdir -p $DL/x && tar -xJf sfpi.txz -C $DL/x || return 1
    local top=$DL/x/sfpi; [ -x $top/compiler/bin/riscv-tt-elf-g++ ] || top=$DL/x
    [ -x $top/compiler/bin/riscv-tt-elf-g++ ] || return 1
    mv $top $B/runtime/sfpi || return 1
  fi
  (cd $B/runtime && sha256sum -c --quiet $S/SHA256SUMS.sfpi) || return 1
  touch $T/DONE-msfpi
}

# the read-only telemetry sampler's CPU proof (task 1500): no device is open, so it must find the two libraries,
# resolve its nine symbols and stay off. Its result is recorded in telem-proof.txt and never fails the setup.
# python -I leaves the script's folder and PYTHONPATH out, so the paths of ttnn are set here, as imp1486.py does.
telem() {
  mkdir -p $K/check && cd $K/check || return 1
  local trace=""; command -v strace > /dev/null && trace="strace -f -e trace=openat,open -o $K/check/trace-telem.txt"
  $PYENV T1500_TELEM_OUT=/dev/null $trace $T/venv/bin/python -I -B -c '
import os, runpy, sys
sys.path[:0] = [os.environ["W"], os.environ["B"] + "/ttnn", os.environ["B"] + "/tools"]
runpy.run_path(sys.argv[1], run_name="__main__")' $K/telem1500.py > $K/telem-proof.txt 2>&1
  local rc=$? opened="no strace"
  [ -n "$trace" ] && opened=$(grep -cE "$DEVPATHS" trace-telem.txt)
  echo "TELEM_PROOF rc $rc; device paths opened: $opened; tree main-${MAIN:0:12}" >> $K/telem-proof.txt
  say "telem proof: $(grep -aE '^(SYMBOLS|CONTEXT0_EXISTS|ATTACH_WITHOUT_DEVICE|TELEM_PROOF)|Error' $K/telem-proof.txt | cut -c1-200 | tr '\n' '|')"
  return 0
}

check() {
  [ -e $T/DONE-mcheck ] && return 0
  [ -e $T/DONE-msfpi ] || return 1
  mkdir -p $K/check && cd $K/check || return 1
  local trace=""; command -v strace > /dev/null && trace="strace -f -e trace=openat,open -o $K/check/trace.txt"
  $PYENV $trace $T/venv/bin/python -I -B $K/imp1486.py > $K/check/imp.log 2>&1
  local rc=$?; grep -a IMPORT_OK $K/check/imp.log || { tail -n 5 $K/check/imp.log | cut -c1-300; return 1; }
  if [ -n "$trace" ]; then
    local opened; opened=$(grep -cE "$DEVPATHS" trace.txt)
    say "import rc $rc; traced lines $(wc -l < trace.txt), device paths opened: $opened"
    [ "$opened" = 0 ] || return 1
  else
    say "import rc $rc; no strace on this box"
  fi
  $B/runtime/sfpi/compiler/bin/riscv-tt-elf-g++ --version | head -n 1
  [ $rc = 0 ] || return 1
  telem
  touch $T/DONE-mcheck
}

# one step in its own pinned process, under its time limit (timeout ends the step's whole process group)
step() {
  local lim=300; [ "$1" = src ] && lim=900
  say "$1: start"
  $PIN timeout -k 10 $lim bash $SELF _$1
  local rc=$?
  [ $rc = 0 ] || { say "$1: rc $rc"; echo "SETUP1486_FAIL $1"; return 1; }
  say "$1: done"
}
case ${1:-all} in
  all) for s in src bundle sfpi check; do step $s || exit 1; done
       say "all done: $(ls $T | grep -c '^DONE-m') DONE-m files; /mnt/raid $(df -h --output=avail,pcent /mnt/raid | tail -n 1)"
       echo SETUP1486_OK ;;
  src|bundle|sfpi|check|telem) step "$1" || exit 1 ;;
  _src|_bundle|_sfpi|_check|_telem) "${1#_}" ;;
  *) echo "all | src | bundle | sfpi | check | telem"; exit 2 ;;
esac
