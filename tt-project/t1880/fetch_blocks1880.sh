#!/bin/bash
# Task 1880: copy a sample of 64-token blocks of the authors' block-0 Q and K (after norm + rotary, bf16,
# Flash text case, seed 42, forward 1; task 1843's b0steps-bf16 on yyz2-d30u08) to blx04, as raw bytes.
# File reads only on yyz2-d30u08 (dd), no computation there. The whole files (2 x 469 MB) would hold the shared
# route (about 240 KB/s) for over an hour; the sample is 2 x 97 MB.
# Layout of qr.pt / kr.pt: torch zip, entry data/0 stored at byte 640, [1, 32712, 7168] bf16, row-major.
# One block per ssh session, one session at a time (the shared connection refuses extra sessions); a rerun
# skips the blocks already here.
set -u
OUT=${1:-/home/smarton/fasth3/data/t1880/in}
Q=/mnt/raid/smarton/fasth3-t1843/b0steps-bf16
ROW=14336; BLK=$((64 * ROW)); OFF0=640; NBLK=512; LAST=$((8 * ROW))
blocks=$( { seq 0 8; for s in 64 128 192 256 320 384 448; do echo $((s - 1)); echo $s; done; echo 510; echo 511;
            seq 12 6 504; } | sort -n | uniq )
echo "$blocks" > "$OUT/blocks.txt"
mkdir -p "$OUT/qr" "$OUT/kr"
rm -f "$OUT/DONE"
for pass in 1 2 3 4 5 6; do
  missing=0
  for b in $blocks; do
    len=$BLK; [ "$b" -eq $((NBLK - 1)) ] && len=$LAST
    for n in kr qr; do
      f="$OUT/$n/b$b.bin"
      [ -f "$f" ] && [ "$(stat -c %s "$f")" -eq "$len" ] && continue
      timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 \
        "dd if=$Q/$n.pt iflag=skip_bytes,count_bytes skip=$((OFF0 + b * BLK)) count=$len bs=1M status=none" \
        > "$f.part" 2>> "$OUT/fetch.err"
      if [ "$(stat -c %s "$f.part")" -eq "$len" ]; then mv "$f.part" "$f"; else missing=$((missing + 1)); sleep 3; fi
    done
  done
  echo "pass $pass missing $missing $(TZ=America/Los_Angeles date '+%H:%M:%S PST')" >> "$OUT/fetch.log"
  [ "$missing" -eq 0 ] && break
done
echo "missing $missing $(TZ=America/Los_Angeles date '+%H:%M PST')" > "$OUT/DONE"
