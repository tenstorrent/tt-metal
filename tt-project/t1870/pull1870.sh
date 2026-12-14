#!/bin/bash
# t1870, project host: pull the arms' dumps (no vae-rgb-raw.npy, no frames.yuv) from yyz2-d30u08 into the packet folder.
# The copy lane (ttp copy, --bwlimit=2000) gave about 0.3 MB/s at 02:44 PST 12-14, so the most-wanted files go first:
#   1 every arm: meta, logs, sound rows, s42/audio.{wav,npy}
#   2 v6, t6, then p6, v4, t4: f00-v (forward-1 velocity), final-video, vae-latent, start-video, f00-x
#   3 the rest (f01.. video rows). A relaunch is safe: rsync skips what is there and resumes a partial file.
#   pull1870.sh yuv        v6 and t6 s42/frames.yuv only (376 MB each); not part of the default pull
set -uo pipefail
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
P=/home/smarton/fasth3/data/flash-fl-voice-packet
SRC=yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1870/out/
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
X="--exclude=vae-rgb-raw.npy --exclude=frames.yuv --exclude=/SHA256SUMS* --exclude=/*/done --exclude=/*/s42/done"
bad=0
step() { # step <name> <rsync filter args...>
  local name=$1 rc=0
  shift
  $TTP copy -- rsync -a -z --partial --rsync-path="nice -n 19 rsync" -e "$SSH" --prune-empty-dirs "$@" $SRC $P/ || rc=$?
  echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST step $name: rc $rc"
  [ $rc = 0 ] || bad=$rc
}
if [ "${1:-}" = yuv ]; then
  step yuv --include='/v6/' --include='/t6/' --include='/*/s42/' --include='/*/s42/frames.yuv' --exclude='*'
  exit $bad
fi
step small $X --exclude='f??-v.npy' --exclude='f??-x.npy' --exclude='*-video.npy' --exclude='vae-latent.npy'
for a in v6 t6 p6 v4 t4; do
  step "first-$a" --include="/$a/" --include="/$a/dump/" --include="/$a/dump/f00-v.npy" --include="/$a/dump/final-video.npy" \
    --include="/$a/dump/vae-latent.npy" --include="/$a/dump/start-video.npy" --include="/$a/dump/f00-x.npy" --exclude='*'
done
step rest $X
echo "pull1870: rc $bad"
exit $bad
