#!/bin/bash
# FastH3 task 1793, ON yyz2-d30u08: HyperFlow H3 Flash's reference weights (ref2va_bf16) from the public Hugging Face
# repository VideoRebirthAI/hyperflow-h3-flash at revision 6834923e1a9c, by plain curl with no token: config.json, the
# index json and the six safetensors shards only (no code file), one file at a time at 50 MB/s at most, nice 19 and
# idle io class, into /mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16. Each file is checked by size and sha256 against
# in/FILES.ref2va_bf16 (the source's LFS sha256; for the two json files the sha256 of blx04's copy, whose git blob ids
# equal the source's). It resumes. CPU and disk only: nothing here opens a device. Log: pull.log in that folder.
# Exit 0 done (DONE-ref2va_bf16 is there), 3 inputs or room missing, 5 a file failed.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-t1793; F=$T/flash; LANE=/mnt/raid/smarton/fasth3-d30u08
URL=https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/6834923e1a9ca4d15a2349a622b6677bea1404cb
case $(hostname -s) in bh-glx-803-d30u08) ;; *) echo "this is $(hostname -s), not yyz2-d30u08"; exit 2 ;; esac
cd $T || exit 3
say() { echo "pull1793 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
[ -s in/FILES.ref2va_bf16 ] || { echo "missing: in/FILES.ref2va_bf16"; exit 3; }
exec >> $T/pull.log 2>&1
exec 8> $T/pull.lock; flock -n 8 || { say "another pull runs"; exit 0; }
[ ! -e DONE-ref2va_bf16 ] || { say "already done"; exit 0; }
n=$(wc -l < in/FILES.ref2va_bf16); [ "$n" = 8 ] || { say "$n lines in the list, 8 expected"; exit 3; }
free=$(df --output=avail -BG /mnt/raid | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 130 ] || { say "only $free GB free on /mnt/raid: 28 GB more would leave under 100 GB"; exit 3; }
mkdir -p $F/ref2va_bf16 home || exit 3
say "8 files from $URL (no token), free $free GB"
while read -r sum size f; do
  case $f in ref2va_bf16/config.json|ref2va_bf16/diffusion_pytorch_model.safetensors.index.json|ref2va_bf16/diffusion_pytorch_model-0000[1-6]-of-00006.safetensors) ;; *) say "not a file of the list: $f"; exit 3 ;; esac
  have=$(stat -c %s $F/$f 2>/dev/null || echo 0)
  if [ "$have" != "$size" ]; then
    ok=0
    for i in 1 2 3; do
      env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home nice -n 19 ionice -c3 \
        curl -q --fail --location --silent --show-error --connect-timeout 30 --max-time 1500 --limit-rate 50M -C - \
        -o $F/$f $URL/$f 8>&- && { ok=1; break; }
      say "try $i failed: $f"; sleep 10
    done
    [ $ok = 1 ] || { say "FAILED: $f did not download in 3 tries"; exit 5; }
    have=$(stat -c %s $F/$f 2>/dev/null || echo 0)
  fi
  [ "$have" = "$size" ] || { say "FAILED: $f has $have bytes, $size expected"; exit 5; }
  say "have $f ($size bytes)"
done < in/FILES.ref2va_bf16
awk '{print $1 "  " $3}' in/FILES.ref2va_bf16 > $F/SHA256SUMS.ref2va_bf16
(cd $F && nice -n 19 ionice -c3 sha256sum -c --quiet SHA256SUMS.ref2va_bf16) || { say "FAILED: sha256"; exit 5; }
# one folder for MINIMAX_H3_FLASH_PATH: the lane's first + last partition beside it, by a link
[ -e $F/fl2va_bf16 ] || ln -s $LANE/models/flash/fl2va_bf16 $F/fl2va_bf16
touch DONE-ref2va_bf16
say "DONE ref2va_bf16: $(du -sh --apparent-size $F/ref2va_bf16 | cut -f1), 8 of 8 sha256 equal to the source, free $(df --output=avail -BG /mnt/raid | tail -n 1 | tr -dc 0-9) GB"
