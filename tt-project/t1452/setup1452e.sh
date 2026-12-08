#!/bin/bash
# FastH3 task 1452, box side, ErosMax lane (the coordinator's order of 13:00 PST 12-07): stage tt-metal ltx-rt
# 74d30a3909cd (source from public GitHub, the built files from blx04's bundle), a Python environment and the public
# weights under /mnt/raid/smarton/fasth3-dev1452. Host CPU only (4 CPUs, nice 10): no step opens a device, and no
# token or key is used (weights and code come from their public sources, checked against blx04's sha256 lists).
#   setup1452e.sh eros                  the ErosMax v1.0 low-step file, stored as models/v1/v1t.safetensors
#   setup1452e.sh rest                  src bundle sfpi venv check parts, in that order (needs the staged files)
#   setup1452e.sh src | bundle | sfpi | venv | check | parts | upscaler
# Each step leaves a DONE-<step> file and is skipped on a rerun. Downloads go to folders of their own.
set -u
T=/mnt/raid/smarton/fasth3-dev1452
SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0
SFPI_URL=https://github.com/tenstorrent/sfpi/releases/download/7.95.0/sfpi_7.95.0_x86_64_debian.txz
SFPI_SHA=f74bb1f4a5525f679cc92c2d0a3b86f32b3efa08f9279623123dd598f59bf6ad
EROS_URL=https://huggingface.co/TenStrip/10Eros-Max/resolve/main/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors
EROS_SHA=204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b
EROS_SIZE=40222982712
UPS_SHA=e45171c819d6e80b288ec10b164160632a0da661833174d5d4d1818e3defe4e9
UPS_URL=https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors
UPS_SRC_SHA=6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909
B=$T/tt-metal-${SHA:0:12}; M=$T/models/minimax-h3; V=$T/models/v1; DL=$T/dl-erosmax
# CPUs 0,3,32,35: off the two weka cores (1, 2) and their siblings, and off the 4-31 a CPU render of ours may hold
PIN="taskset -c ${CPUS1452:-0,3,32,35} nice -n 10"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
HFENV="$CLEAN HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1"
say() { echo "setup1452e $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*"; }
fail() { say "FAILED $*"; exit 1; }
mkdir -p $T/home $T/tmp $T/hf-home $T/uv-cache $T/models || exit 1
cd $T || exit 1
staged() { (cd $T && sha256sum -c --quiet MANIFEST.sha256) || { say "the staged files do not match MANIFEST.sha256"; return 1; }; }

eros() {
  [ -e $T/DONE-eros ] && return 0
  mkdir -p $DL $V || return 1
  # four byte ranges side by side, each appended to its own part file, so a rerun goes on where a part stopped
  local n=4 chunk=$(( (EROS_SIZE + 3) / 4 )) i k from to want have pids got
  for i in 1 2 3 4 5 6 7 8; do
    pids=""; got=0
    for k in 0 1 2 3; do
      from=$((k * chunk)); to=$((from + chunk - 1)); [ $to -ge $EROS_SIZE ] && to=$((EROS_SIZE - 1))
      want=$((to - from + 1)); have=$(stat -c %s $DL/part$k 2> /dev/null || echo 0); got=$((got + have))
      [ $have -gt $want ] && { say "eros: part$k is longer than its range"; return 1; }
      [ $have -eq $want ] && continue
      $PIN $CLEAN curl -fsSL --connect-timeout 30 --speed-limit 100000 --speed-time 60 -r $((from + have))-$to $EROS_URL >> $DL/part$k &
      pids="$pids $!"
    done
    say "eros: round $i starts with $got of $EROS_SIZE bytes"
    [ -z "$pids" ] && break
    wait $pids
    sleep 3
  done
  got=0; for k in 0 1 2 3; do got=$((got + $(stat -c %s $DL/part$k 2> /dev/null || echo 0))); done
  [ $got -eq $EROS_SIZE ] || { say "eros: $got of $EROS_SIZE bytes after 8 rounds"; return 1; }
  say "eros: all bytes here, joining and checking"
  $PIN cat $DL/part0 $DL/part1 $DL/part2 $DL/part3 > $DL/v1t.part || return 1
  echo "$EROS_SHA  $DL/v1t.part" | $PIN sha256sum -c --quiet || { say "eros: sha256 differs from blx04's v1t.safetensors"; return 1; }
  mv $DL/v1t.part $V/v1t.safetensors || return 1
  rm -f /mnt/raid/smarton/fasth3-dev1452/dl-erosmax/part0 /mnt/raid/smarton/fasth3-dev1452/dl-erosmax/part1 \
    /mnt/raid/smarton/fasth3-dev1452/dl-erosmax/part2 /mnt/raid/smarton/fasth3-dev1452/dl-erosmax/part3
  touch $T/DONE-eros
}

src() {
  [ -e $T/DONE-src ] && return 0
  mkdir -p $B && cd $B || return 1
  [ -d .git ] || $CLEAN git init -q . || return 1
  $CLEAN git remote get-url origin > /dev/null 2>&1 || $CLEAN git remote add origin https://github.com/tenstorrent/tt-metal.git
  $PIN $CLEAN git fetch -q --depth 1 origin $SHA || return 1
  $CLEAN git checkout -q --detach $SHA || return 1
  [ "$($CLEAN git rev-parse HEAD)" = $SHA ] || return 1
  $PIN $CLEAN git submodule update -q --init --depth 1 || $PIN $CLEAN git submodule update -q --init || return 1
  $CLEAN git submodule status | grep -v '^ ' && return 1
  touch $T/DONE-src
}

bundle() {
  [ -e $T/DONE-bundle ] && return 0
  [ -e $T/DONE-src ] || return 1
  staged || return 1
  cd $B || return 1
  $PIN tar -xJf $T/ship/bundle.tar.xz || return 1
  [ -e build ] || ln -s build_Release build || return 1
  [ -s ttnn/ttnn/_ttnn.so ] && [ -s build_Release/lib/_ttnncpp.so ] && [ -s build_Release/lib/libtt_metal.so ] || return 1
  # every shared library the two python modules need must resolve from the tree, /opt/openmpi or the system
  LD_LIBRARY_PATH=$B/build_Release/lib ldd ttnn/ttnn/_ttnn.so build_Release/lib/libtt_metal.so > $T/ldd.txt 2>&1
  if grep -q 'not found' $T/ldd.txt; then grep 'not found' $T/ldd.txt | sort -u | head -5; return 1; fi
  touch $T/DONE-bundle
}

sfpi() {
  [ -e $T/DONE-sfpi ] && return 0
  [ -e $T/DONE-bundle ] || return 1
  mkdir -p $T/dl-sfpi && cd $T/dl-sfpi || return 1
  [ -s sfpi.txz ] && echo "$SFPI_SHA  sfpi.txz" | sha256sum -c --quiet 2> /dev/null || \
    $PIN $CLEAN curl -fsSL --retry 3 -o sfpi.txz $SFPI_URL || return 1
  echo "$SFPI_SHA  sfpi.txz" | sha256sum -c --quiet || return 1
  [ ! -e $B/runtime/sfpi ] || return 1
  mkdir -p $T/dl-sfpi/x && $PIN tar -xJf sfpi.txz -C $T/dl-sfpi/x || return 1
  local top=$T/dl-sfpi/x/sfpi; [ -x $top/compiler/bin/riscv-tt-elf-g++ ] || top=$T/dl-sfpi/x
  [ -x $top/compiler/bin/riscv-tt-elf-g++ ] || return 1
  mv $top $B/runtime/sfpi || return 1
  (cd $B/runtime && $PIN sha256sum -c --quiet $T/in/SHA256SUMS.sfpi) || return 1
  touch $T/DONE-sfpi
}

venv() {
  [ -e $T/DONE-venv ] && return 0
  staged || return 1
  [ -x $T/venv/bin/python ] || $PIN $CLEAN UV_CACHE_DIR=$T/uv-cache uv venv -q --python /usr/bin/python3.10 $T/venv || return 1
  $PIN $CLEAN UV_CACHE_DIR=$T/uv-cache uv pip install -q --python $T/venv/bin/python --no-deps --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu -r $T/in/req1452.txt || return 1
  touch $T/DONE-venv
}

check() {
  [ -e $T/DONE-check ] && return 0
  [ -e $T/DONE-sfpi ] && [ -e $T/DONE-venv ] || return 1
  mkdir -p $T/tmp/check && cd $T/tmp/check || return 1
  local trace=""; command -v strace > /dev/null && trace="strace -f -e trace=openat,open -o $T/tmp/check/trace.txt"
  $PIN $CLEAN TT_VISIBLE_DEVICES= W=$B B=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B HF_HUB_OFFLINE=1 \
    TT_METAL_CACHE=$T/tmp/check/jit $trace $T/venv/bin/python -I -B $T/bin/imp1452e.py > $T/tmp/check/imp.log 2>&1
  local rc=$?; grep -a IMPORT_OK $T/tmp/check/imp.log || { tail -n 5 $T/tmp/check/imp.log; return 1; }
  if [ -n "$trace" ]; then
    local opened; opened=$(grep -cE '/dev/tenstorrent|/sys/bus/pci|/dev/hugepages|/proc/bus/pci' trace.txt)
    say "import rc $rc; traced lines $(wc -l < trace.txt), device paths opened: $opened"
    [ "$opened" = 0 ] || return 1
  else
    say "import rc $rc; no strace on this box"
  fi
  $B/runtime/sfpi/compiler/bin/riscv-tt-elf-g++ --version | head -n 1
  [ $rc = 0 ] && touch $T/DONE-check
}

parts() {
  [ -e $T/DONE-parts ] && return 0
  [ -e $T/DONE-venv ] || return 1
  staged || return 1
  local i
  for i in 1 2 3; do
    $PIN $HFENV $T/venv/bin/python -I -B -c '
import sys
from huggingface_hub import snapshot_download
snapshot_download("MiniMaxAI/MiniMax-H3", local_dir=sys.argv[1], token=False, max_workers=4, allow_patterns=[
    "text_encoder/*", "vae/*", "audio_vae/*", "tokenizer/*", "processor/*", "scheduler/*", "audio_scheduler/*",
    "model_index.json", "modular_model_index.json", "transformer/config.json"])' $M > $T/hf-h3.$i.log 2>&1
    say "parts: download call $i rc $?"
    [ -e $M/modular_model_index.json ] || cp $T/in/modular_model_index.json $M/
    (cd $M && $PIN sha256sum -c --quiet $T/in/SHA256SUMS.h3-parts > $T/hf-h3.sum.log 2>&1) && break
  done
  (cd $M && $PIN sha256sum -c --quiet $T/in/SHA256SUMS.h3-parts) > $T/hf-h3.sum.log 2>&1 || { tail -n 3 $T/hf-h3.sum.log; return 1; }
  # nothing but the listed files, and no pickle among them
  [ "$(cd $M && find . -type f ! -path './.cache/*' | wc -l)" = "$(wc -l < $T/in/SHA256SUMS.h3-parts)" ] || { say "file count differs from the list"; return 1; }
  [ -z "$(cd $M && find . -type f ! -path './.cache/*' ! -name '*.safetensors' ! -name '*.json' ! -name '*.txt' ! -name '*.model' ! -name '*.jinja')" ] || { say "unexpected file type"; return 1; }
  touch $T/DONE-parts
}

upscaler() {
  [ -e $T/DONE-upscaler ] && return 0
  echo "$UPS_SHA  $T/models/upscaler/upscaler.safetensors" | $PIN sha256sum -c --quiet || return 1
  touch $T/DONE-upscaler
}

upsdl() {  # the public file fetched on the box (blx04's link is slow); task 1104's checked copy is re-made from it
  [ -e $T/DONE-upscaler ] && return 0
  local D=$T/dl-upscaler U=$T/models/upscaler
  mkdir -p $D $U || return 1
  if ! echo "$UPS_SRC_SHA  $D/public.safetensors" | sha256sum -c --quiet 2> /dev/null; then
    $PIN $CLEAN curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 100000 --speed-time 60 -o $D/public.safetensors $UPS_URL || { say "upsdl: download failed"; return 1; }
    echo "$UPS_SRC_SHA  $D/public.safetensors" | $PIN sha256sum -c --quiet || { say "upsdl: the public file's sha256 differs"; return 1; }
  fi
  $PIN $CLEAN $T/venv/bin/python -I $T/bin/ups1452.py $D/public.safetensors $T/bin/ups-header.bin $U/upscaler.safetensors.new || return 1
  echo "$UPS_SHA  $U/upscaler.safetensors.new" | $PIN sha256sum -c --quiet || { say "upsdl: the re-made copy's sha256 differs"; return 1; }
  mv -f $U/upscaler.safetensors.new $U/upscaler.safetensors
  touch $T/DONE-upscaler
}

sizes() { say "$(du -sh $T 2> /dev/null | cut -f1) in $T; /mnt/raid $(df -h --output=avail,pcent /mnt/raid | tail -n 1)"; }
run() { say "$1: start"; "$1" || { sizes; fail "$1"; }; say "$1: done"; }
case ${1:-} in
  rest) run src
    # the staged files come over blx04's slow link while src runs: give them up to 20 more minutes
    for i in $(seq 60); do (cd $T && sha256sum -c --quiet MANIFEST.sha256) > /dev/null 2>&1 && break; sleep 20; done
    for s in bundle sfpi venv check parts; do run $s; done; sizes; say "rest done" ;;
  eros) run eros; sizes ;;
  fin) for s in check parts; do run $s; done; sizes
    bash $T/bin/job1452e.sh collect collect1 || fail "collect"; say "fin done" ;;
  src|bundle|sfpi|venv|check|parts|upscaler) run "$1" ;;
  upsdl) run upsdl; sizes ;;
  *) echo "eros | rest | fin | src | bundle | sfpi | venv | check | parts | upscaler | upsdl"; exit 2 ;;
esac
