#!/bin/bash
# FastH3 task 1467, box side (yyz2-d35u08), host CPU only: what the HyperFlow Flash timing order (message id 3970)
# needs, staged under /mnt/raid/smarton/fasth3-dev1452 beside task 1452's lane (from tt-project/t1452/setup1452e.sh).
# Nothing here opens a device, nothing is written outside that folder, no token is read (token=False, own HF_HOME).
# Every call ends by itself after SECS seconds (30..280); the same call again goes on where it stopped.
#   setup1467.sh flash SECS     the Flash weights from public Hugging Face VideoRebirthAI/hyperflow-h3-flash into the
#                               new folder models/flash: config, index and safetensors of fl2va_bf16, then of
#                               ref2va_bf16 (no code file), each checked against blx04's list (in/SHA256SUMS.flash)
#   setup1467.sh srca SECS      the author's branch source (pshah/hyperflow-flash at 4bf18ea1f153) from public GitHub
#   setup1467.sh port SECS SHA  the port's python tree tree-SHA from ship/port-SHA.tar (packed on blx04)
#   setup1467.sh state          read only: the DONE files and sizes
# Exit: 0 the step is done (its DONE file is there), 7 out of time (call again), 1 failed, 2 bad arguments.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-dev1452
SHAA=4bf18ea1f1538661292cdb6167b1870b8fb50eb4; BA=$T/tt-metal-${SHAA:0:12}
# CPUs 0,3,32,35: off the two weka cores (1, 2) and their siblings, and off the 4-31 a CPU render of ours may hold
PIN="taskset -c 0,3,32,35 nice -n 10"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
HFENV="$CLEAN HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1"
say() { echo "setup1467 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
case $(hostname -s) in bh-glx-803-d35u08) ;; *) echo "this is $(hostname -s), not yyz2-d35u08"; exit 2 ;; esac
STEP=${1:-}; SECS=${2:-0}
case $SECS in ''|*[!0-9]*) echo "seconds"; exit 2 ;; esac
END=$(($(date +%s) + SECS))
left() { echo $((END - $(date +%s))); }
cd $T || exit 1
exec 8> $T/setup1467.lock
flock -n 8 || { say "another setup1467 call runs"; exit 7; }

flash() {
  [ -e $T/DONE-flash ] && return 0
  [ -e $T/DONE-venv ] && [ -s $T/in/SHA256SUMS.flash ] || { say "flash: the venv or in/SHA256SUMS.flash is missing"; return 1; }
  local F=$T/models/flash sub rc l
  mkdir -p $F || return 1
  for sub in fl2va_bf16 ref2va_bf16; do
    [ -e $T/DONE-flash-$sub ] && continue
    if [ ! -e $T/DL-flash-$sub ]; then
      l=$(left); [ $l -ge 20 ] || return 7
      $PIN $HFENV timeout -s TERM -k 10 $l $T/venv/bin/python -I -B -c '
import sys
from huggingface_hub import snapshot_download
sub = sys.argv[2]
snapshot_download("VideoRebirthAI/hyperflow-h3-flash", local_dir=sys.argv[1], token=False, max_workers=4, allow_patterns=[
    sub + "/config.json", sub + "/diffusion_pytorch_model.safetensors.index.json", sub + "/diffusion_pytorch_model-*.safetensors"])' $F $sub >> $T/hf-flash.log 2>&1
      rc=$?
      say "flash: $sub download rc $rc, $(du -sh $F 2> /dev/null | cut -f1) in models/flash, /mnt/raid free $(df -h --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
      case $rc in 0) touch $T/DL-flash-$sub ;; 124|137|143) return 7 ;; *) tail -n 3 $T/hf-flash.log | cut -c1-300; return 1 ;; esac
    fi
    l=$(left); [ $l -ge 100 ] || return 7
    (cd $F && grep "  $sub/" $T/in/SHA256SUMS.flash | $PIN timeout -k 10 $l sha256sum -c --quiet) > $T/hf-flash.sum.log 2>&1; rc=$?
    case $rc in 0) touch $T/DONE-flash-$sub; say "flash: $sub matches blx04's list" ;; 124|137) return 7 ;;
      *) say "flash: $sub differs from blx04's list"; tail -n 3 $T/hf-flash.sum.log | cut -c1-300; return 1 ;; esac
  done
  # nothing but the listed files, and only json and safetensors among them
  [ "$(cd $F && find . -type f ! -path './.cache/*' | wc -l)" = "$(wc -l < $T/in/SHA256SUMS.flash)" ] || { say "flash: file count differs from the list"; return 1; }
  [ -z "$(cd $F && find . -type f ! -path './.cache/*' ! -name '*.safetensors' ! -name '*.json')" ] || { say "flash: unexpected file type"; return 1; }
  touch $T/DONE-flash
}

srca() {
  [ -e $T/DONE-srca ] && return 0
  mkdir -p $BA && cd $BA || return 1
  [ -d .git ] || $CLEAN git init -q . || return 1
  $CLEAN git remote get-url origin > /dev/null 2>&1 || $CLEAN git remote add origin https://github.com/tenstorrent/tt-metal.git
  local rc
  if [ "$($CLEAN git rev-parse -q --verify HEAD 2> /dev/null)" != $SHAA ]; then
    $PIN $CLEAN timeout -k 10 $(left) git fetch -q --depth 1 origin $SHAA; rc=$?
    case $rc in 0) ;; 124|137) return 7 ;; *) return 1 ;; esac
    $CLEAN git checkout -q --detach $SHAA || return 1
  fi
  [ "$($CLEAN git rev-parse HEAD)" = $SHAA ] || return 1
  [ "$(left)" -ge 20 ] || return 7
  $PIN $CLEAN timeout -k 10 $(left) git submodule update -q --init --depth 1; rc=$?
  case $rc in 0) ;; 124|137) return 7 ;; *) [ "$(left)" -ge 20 ] || return 7
    $PIN $CLEAN timeout -k 10 $(left) git submodule update -q --init; rc=$?
    case $rc in 0) ;; 124|137) return 7 ;; *) return 1 ;; esac ;; esac
  $CLEAN git submodule status | grep -v '^ ' && return 1
  touch $T/DONE-srca
}

port() {
  local sha=${1:-}
  case $sha in ''|*[!0-9a-f]*) echo "port: the commit, 12 hex digits"; return 2 ;; esac
  [ ${#sha} = 12 ] || { echo "port: the commit, 12 hex digits"; return 2; }
  [ -e $T/DONE-port-$sha ] && return 0
  local W=$T/tree-$sha tar=$T/ship/port-$sha.tar
  [ -s $tar ] && [ -s $tar.sha256 ] && [ -s $T/ship/port-$sha.files ] || { say "port: ship/port-$sha.tar, .sha256 or .files is missing"; return 1; }
  (cd $T/ship && sha256sum -c --quiet port-$sha.tar.sha256) || { say "port: the tar differs from its sha256"; return 1; }
  [ ! -e $W ] || { say "port: $W is there without its DONE file: left as it is"; return 1; }
  mkdir -p $W.new && $PIN tar -xf $tar -C $W.new || return 1
  (cd $W.new && $PIN sha256sum -c --quiet $T/ship/port-$sha.files) || { say "port: a file differs from blx04's list"; return 1; }
  [ "$(cd $W.new && find . -type f | wc -l)" = "$(wc -l < $T/ship/port-$sha.files)" ] || { say "port: file count differs"; return 1; }
  mv $W.new $W && touch $T/DONE-port-$sha
}

case $STEP in
  flash|srca) say "$STEP: start, $SECS s"; [ $SECS -ge 30 ] && [ $SECS -le 280 ] || { echo "30..280 s"; exit 2; }
    $STEP; rc=$?; say "$STEP: rc $rc"; exit $rc ;;
  port) say "port ${3:-}: start"; port "${3:-}"; rc=$?; say "port: rc $rc"; exit $rc ;;
  state) ls $T | grep -E '^(DONE|DL)-' | tr '\n' ' '; echo; du -sh $T/models/flash $BA $T/tree-* 2> /dev/null | tr '\n' ' '; echo
    say "/mnt/raid free $(df -h --output=avail /mnt/raid | tail -n 1 | tr -d ' '), load $(cut -d' ' -f1-3 /proc/loadavg)" ;;
  *) echo "flash SECS | srca SECS | port 0 SHA | state"; exit 2 ;;
esac
