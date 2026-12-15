#!/bin/bash
# task 1917, run 7674: copy the cut twin's last block state (forward 4, block 40) and its logs from yyz2-c31u02 to the
# project host. Resumable (rsync --partial), sha256 checked; reads only on that box, at nice 19. No other box is touched.
set -u
SH=yyz2-c31u02; SD=/mnt/raid/smarton/fasth3-t1917/cpu1917/ref-fl107-s42-bf16
L=/home/smarton/fasth3/data/t1917/r4h; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
say() { echo "[$(TZ=America/Los_Angeles date '+%H:%M:%S PST')] $*"; }
mkdir -p $L/c31-logs
for try in $(seq 1 40); do
  if [ ! -s $L/.sum-block-ckpt.pt ]; then
    s=$(timeout 300 $S $SH "nice -n 19 sha256sum $SD/block-ckpt.pt" 2>/dev/null | cut -d' ' -f1)
    [ ${#s} = 64 ] && echo $s > $L/.sum-block-ckpt.pt && say "sha256 on the box: $s"
  fi
  if [ -s $L/.sum-block-ckpt.pt ]; then
    timeout 900 ttp copy -- rsync -a --partial-dir=.part --timeout=60 $SH:$SD/run.log $SH:$SD/progress.jsonl $SH:$SD/start.json $SH:$SD/status.txt $L/c31-logs/ 2>&1 | tail -2
    timeout 1500 ttp copy -- rsync -a --partial-dir=.part --timeout=60 $SH:$SD/block-ckpt.pt $L/block-ckpt.pt 2>&1 | tail -2
    if [ -s $L/block-ckpt.pt ] && [ "$(sha256sum $L/block-ckpt.pt | cut -d' ' -f1)" = "$(cat $L/.sum-block-ckpt.pt)" ]; then
      say "block-ckpt.pt is here, sha256 equal: $(stat -c %s $L/block-ckpt.pt) bytes"; exit 0
    fi
  fi
  say "try $try: not yet (the box may be in its second reboot)"; sleep 60
done
say "gave up after 40 tries"; exit 3
