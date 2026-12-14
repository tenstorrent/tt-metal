#!/bin/bash
# fetchlx1876.sh: on yyz2-d26u08, fetch the LightX2V v1.3 adapter for task 1876 from the public Hugging Face repo
# lightx2v/Minimax-h3-Turbo (no token), after fetch1876.sh ended (so never more than 2 files at once), at most
# 50 MB/s, nice 19, idle io, sha256 checked against the project's list. Ends 0 with lx/adapter.ok.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd)
say() { echo "[fetchlx1876 $(date -u +%FT%TZ)] $*"; }
case $T in /home/smarton/fasth3-t1876) ;; *) say "STOP: runs only from /home/smarton/fasth3-t1876"; exit 3 ;; esac
LX=minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
SHA=97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b
URL=https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/$LX
n=0; until [ -e $T/detach/fetch1876.rc ]; do n=$((n + 1)); [ $n -gt 360 ] && { say "STOP: fetch1876 not over after 30 min"; exit 6; }; sleep 5; done
mkdir -p $T/lx $T/home
for try in 1 2 3; do
  [ -s $T/lx/$LX ] && echo "$SHA  $T/lx/$LX" | nice -n 19 sha256sum -c --quiet - > /dev/null 2>&1 && { touch $T/lx/adapter.ok; say "adapter is here, sha256 ok"; exit 0; }
  env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home nice -n 19 ionice -c3 curl -q --fail --location --silent \
    --show-error --connect-timeout 30 --max-time 1500 --limit-rate 50M -C - -o $T/lx/$LX "$URL" < /dev/null || { say "fetch try $try failed"; sleep 10; continue; }
  echo "$SHA  $T/lx/$LX" | nice -n 19 sha256sum -c --quiet - > /dev/null 2>&1 || { say "sha256 wrong on try $try"; rm -f $T/lx/$LX; }
done
[ -s $T/lx/$LX ] && echo "$SHA  $T/lx/$LX" | nice -n 19 sha256sum -c --quiet - > /dev/null 2>&1 && { touch $T/lx/adapter.ok; say "adapter is here, sha256 ok"; exit 0; }
say "STOP: the adapter did not arrive whole from the public repo"; exit 5
