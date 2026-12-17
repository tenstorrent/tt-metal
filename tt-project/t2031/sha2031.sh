#!/bin/bash
# task 2031, read-only: sha256 of every file of a raw text_encoder folder, shards with direct IO (the page cache of
# running jobs is left alone), at nice 19 and idle io class. Used on both sides: `bash -s <dir> <parallel>` or `bash sha2031.sh <dir> <parallel>`.
D=${1:?dir}; P=${2:-4}
cd "$D" || exit 3
one() {
  case "$1" in
    *.safetensors) h=$(dd if="$1" iflag=direct bs=16M status=none | sha256sum | cut -d' ' -f1) ;;
    *) h=$(sha256sum < "$1" | cut -d' ' -f1) ;;
  esac
  echo "$h  $(stat -c %s "$1")  $1"
}
export -f one
find . -xdev -maxdepth 1 -type f -printf '%P\n' | LC_ALL=C sort | ionice -c 3 nice -n 19 xargs -d '\n' -P "$P" -I{} bash -c 'one "$1"' _ {} | LC_ALL=C sort -k3
echo "SHA_DONE files=$(find . -xdev -maxdepth 1 -type f | wc -l) dirs=$(find . -xdev -mindepth 1 -type d | wc -l) links=$(find . -xdev -type l | wc -l) load=$(cut -d' ' -f1-3 /proc/loadavg)"
