#!/bin/bash
# task 1917: copy a CPU run's block state off its box when it is too big for one stream between two saves
# (R3: 1.67 GB is 23 min at 1.2 MB/s, mirror1917.sh ended each pull after 20 min, so no whole copy ever came).
# The state is cut into N parts on the box (a fixed snapshot: a broken pull resumes), the parts come over N
# streams, are joined here and checked by sha256.
# snapmir1917.sh <alias> <remote OUT folder> <local folder> [<streams, default 2>] [<hours, default 14>]
# On the box it writes only <remote OUT>/snap/ (our own folder). It ends when forward03.pt is here, or after the hours.
set -u
H=${1:?alias}; R=${2:?remote OUT folder}; L=${3:?local folder}; N=${4:-2}; HOURS=${5:-14}
cd /home/smarton/fasth3/tt-metal || exit 2
END=$(( $(date +%s) + HOURS * 3600 ))
mkdir -p "$L/snap"
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
S() { timeout 300 ssh -o BatchMode=yes -o ConnectTimeout=12 "$H" "$@"; }
while [ "$(date +%s)" -lt "$END" ]; do
  timeout 900 ttp copy -- rsync -a --partial --chmod=u+rw --include 'forward*.pt' --include 'progress.jsonl' \
      --include 'run.log' --include 'start.json' --include 'status.txt' --exclude '*' "$H:$R/" "$L/" \
      > "$L/snap/small.log" 2>&1 || echo "$(now) small files: pull failed (code $?)"
  [ -e "$L/forward03.pt" ] && { echo "$(now) forward 4 is here: done"; exit 0; }
  if [ ! -s "$L/snap/pending" ]; then
    meta=$(S "cd '$R' && [ -s block-ckpt.pt ] && mkdir -p snap && rm -f snap/part.* && nice -n 19 ionice -c 3 split -n $N -d block-ckpt.pt snap/part. && cat snap/part.* | nice -n 19 sha256sum | cut -d' ' -f1 && tail -n 1 progress.jsonl | cut -c1-70") \
      || { echo "$(now) snapshot on $H failed"; sleep 60; continue; }
    [ "$(echo "$meta" | sed -n 1p | wc -c)" = 65 ] || { echo "$(now) snapshot on $H gave no sha256"; sleep 60; continue; }
    rm -f "$L"/snap/part.[0-9][0-9]; echo "$meta" > "$L/snap/pending"
    echo "$(now) snapshot on $H in $N parts, taken at: $(echo "$meta" | sed -n 2p)"
  fi
  sha=$(sed -n 1p "$L/snap/pending"); at=$(sed -n 2p "$L/snap/pending")
  pids=
  for i in $(seq 0 $((N - 1))); do
    p=$(printf 'part.%02d' "$i")
    timeout 1500 ttp copy -- rsync -a --partial --chmod=u+rw "$H:$R/snap/$p" "$L/snap/$p" > "$L/snap/$p.log" 2>&1 &
    pids="$pids $!"
  done
  ok=1; for p in $pids; do wait "$p" || ok=0; done
  if [ $ok = 1 ]; then
    got=$(cat "$L"/snap/part.[0-9][0-9] | sha256sum | cut -d' ' -f1)
    if [ "$got" = "$sha" ]; then
      cat "$L"/snap/part.[0-9][0-9] > "$L/block-ckpt.pt.new" && mv "$L/block-ckpt.pt.new" "$L/block-ckpt.pt"
      echo "$at" > "$L/block-ckpt.at"; rm -f "$L/snap/pending" "$L"/snap/part.[0-9][0-9]
      echo "$(now) block state here ($(stat -c %s "$L/block-ckpt.pt") bytes), sha256 as the box's snapshot; taken at: $at"
    else
      echo "$(now) parts here, sha256 differs: a new snapshot"; rm -f "$L/snap/pending" "$L"/snap/part.[0-9][0-9]
    fi
  else
    echo "$(now) a part's pull broke: the next round resumes the same snapshot"
  fi
  sleep 30
done
echo "$(now) the hours are over"
