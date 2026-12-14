#!/bin/bash
# stage1843.sh PART: task 1843 staging on yyz2-d30u08 (our folder /mnt/raid/smarton/fasth3-t1843; no box lock: file copies only).
#   rig     the authors-code rig of task 1792 (code, wrapper, start noise, text state), this task's scripts, then setup
#   states  the authors' saved fp32 states of the 6-step text run: yyz2-c21u08 -> here -> yyz2-d30u08, sha256 checked
set -uo pipefail
PART=${1:?rig or states}
B=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-t1843; S=/home/smarton/fasth3/data/flash-authors-ref/stage/fasth3-t1792
K=/home/smarton/fasth3/tt-metal/tt-project/t1843; R=/home/smarton/fasth3/data/flash-drift/ref-text-s42
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "[stage1843 $PART $(date +%H:%M:%S)] $*"; }
if [ "$PART" = rig ]; then
  $SSH $B "mkdir -p $T/bin1843 $T/ref-text-s42-fp32" || exit 255
  ttp copy -- rsync -a -e "$SSH" --exclude __pycache__ $S/ $B:$T/ || { say "rig copy failed"; exit 1; }
  ttp copy -- rsync -a -e "$SSH" $K/job1843.sh $K/blk1843.py $K/cmpref1843.py $B:$T/bin1843/ || { say "script copy failed"; exit 1; }
  (cd $K && sha256sum job1843.sh blk1843.py cmpref1843.py) | $SSH $B "cd $T/bin1843 && sha256sum -c --quiet -" || { say "scripts differ on the box"; exit 1; }
  say "rig and scripts on the box; starting setup"
  $SSH $B "cd $T && bash bin1843/job1843.sh setup > setup.log 2>&1; echo \$? > setup.rc; tail -3 setup.log"
  exit $($SSH $B "cat $T/setup.rc")
fi
C=yyz2-c21u08; CR=/mnt/raid/smarton/fasth3-t1792/ref-text-s42
mkdir -p $R
ttp copy -- rsync -a -e "$SSH" --include 'forward0?.pt' --include final-latents.pt --include final-audio-latents.pt \
  --include record.json --include run.log --include noise-video.pt --include noise-audio.pt --exclude '*' $C:$CR/ $R/ || { say "fetch from $C failed"; exit 1; }
$SSH $C "cd $CR && sha256sum forward0?.pt final-latents.pt final-audio-latents.pt noise-video.pt noise-audio.pt" > $R/SHA256SUMS.c21u08 || exit 255
(cd $R && sha256sum -c --quiet SHA256SUMS.c21u08) || { say "fetched states differ from $C"; exit 1; }
say "states here, hashes equal to $C"
ttp copy -- rsync -a -e "$SSH" $R/ $B:$T/ref-text-s42-fp32/ || { say "push to $B failed"; exit 1; }
$SSH $B "cd $T/ref-text-s42-fp32 && sha256sum -c --quiet SHA256SUMS.c21u08 && touch STATES.ok" || { say "states differ on $B"; exit 1; }
say "states on $B, hashes equal"
