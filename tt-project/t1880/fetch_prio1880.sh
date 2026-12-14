#!/bin/bash
# Task 1880: the block copy of fetch_blocks1880.sh in a spread-first order, three blocks (kr and qr) per ssh
# session, until a deadline. File reads only on yyz2-d30u08 (dd). A rerun skips the blocks already here.
# usage: fetch_prio1880.sh <out dir> <deadline epoch>
set -u
OUT=${1:-/home/smarton/fasth3/data/t1880/in}; DEADLINE=${2:-0}
Q=/mnt/raid/smarton/fasth3-t1843/b0steps-bf16
ROW=14336; BLK=$((64 * ROW)); OFF0=640; LAST=$((8 * ROW))
prio=$( { seq 0 8; echo 510; seq 12 48 504; seq 36 48 504; echo 63 64 255 256 447 448 | tr ' ' '\n';
          seq 24 24 504; echo 127 128 191 192 319 320 383 384 | tr ' ' '\n'; seq 18 12 504; } | awk '!s[$0]++' )
echo "$prio" > "$OUT/blocks-prio.txt"
mkdir -p "$OUT/qr" "$OUT/kr" "$OUT/tmp"
rm -f "$OUT/DONE"
have() { [ -f "$OUT/kr/b$1.bin" ] && [ -f "$OUT/qr/b$1.bin" ]; }
fetch() {  # the blocks of one session
  local cmd="" b n i=0 t="$OUT/tmp/batch.bin" want=0
  for b in "$@"; do for n in kr qr; do
    cmd="$cmd dd if=$Q/$n.pt iflag=skip_bytes,count_bytes skip=$((OFF0 + b * BLK)) count=$BLK bs=1M status=none;"
    want=$((want + BLK)); done; done
  timeout 200 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "$cmd" > "$t" 2>> "$OUT/fetch.err"
  [ "$(stat -c %s "$t")" -eq "$want" ] || return 1
  for b in "$@"; do for n in kr qr; do
    dd if="$t" of="$OUT/$n/b$b.bin.part" bs=$BLK skip=$i count=1 status=none && mv "$OUT/$n/b$b.bin.part" "$OUT/$n/b$b.bin"
    i=$((i + 1)); done; done
}
# the ragged last block, alone
if ! have 511; then
  for n in kr qr; do
    timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 \
      "dd if=$Q/$n.pt iflag=skip_bytes,count_bytes skip=$((OFF0 + 511 * BLK)) count=$LAST bs=1M status=none" \
      > "$OUT/tmp/l.bin" 2>> "$OUT/fetch.err"
    [ "$(stat -c %s "$OUT/tmp/l.bin")" -eq "$LAST" ] && mv "$OUT/tmp/l.bin" "$OUT/$n/b511.bin"
  done
fi
for pass in 1 2 3; do
  per=3; [ "$pass" -gt 1 ] && per=1
  missing=0; batch=()
  for b in $prio; do
    have "$b" && continue
    batch+=("$b")
    if [ "${#batch[@]}" -ge "$per" ]; then
      [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -ge "$DEADLINE" ] && break 2
      fetch "${batch[@]}" || { missing=$((missing + ${#batch[@]})); sleep 2; }
      echo "pass $pass got ${batch[*]} $(TZ=America/Los_Angeles date '+%H:%M:%S PST')" >> "$OUT/fetch.log"
      batch=()
    fi
  done
  [ "${#batch[@]}" -gt 0 ] && { fetch "${batch[@]}" || missing=$((missing + ${#batch[@]})); }
  [ "$missing" -eq 0 ] && break
done
n=$(ls "$OUT/kr" | grep -c 'bin$')
echo "blocks $n $(TZ=America/Los_Angeles date '+%H:%M PST')" > "$OUT/DONE"
