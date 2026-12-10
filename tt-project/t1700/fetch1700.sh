#!/bin/bash
# Project host side (a copy of task 1634's fetch1634c.sh; the lane comes from BOX1700, the seeds are an argument):
# copies from <lane folder>/t1700/out/<label>/ to $D/out/<label>/, rsync at nice 19 (idle io on the lane).
#   BOX1700=<lane> fetch1700.sh records <label>...                the records and logs only (small)
#   BOX1700=<lane> fetch1700.sh blocks <label>...                 a blocks label: the records, logs and every mp4
#        (the blocks arm keeps no frames and no latent rows; nothing is packed)
#   BOX1700=<lane> fetch1700.sh clips <case> <seeds a,b,c> <label>...   the timed clips of each label: mp4, latent
#        rows, sound and the frames packed by pack1700.sh (which runs on the lane under the lane's lock); the frames
#        are unpacked here through fasth3-cpu and checked against the sha256 the lane wrote. Warm clips are not copied.
#        FETCH1700_SMALL=1 (default off): no frames, only mp4, latent rows and sound (the frames stay on the lane).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; CPU=$P/harness/bin/fasth3-cpu
D=${T1700_ROOT:-/home/smarton/fasth3/data/t1700}
BOX=${BOX1700:-}
case $BOX in yyz2-c21u08|yyz2-d30u08) Q=/mnt/raid/smarton/fasth3-${BOX#yyz2-}/t1700 ;; *) echo "fetch1700: BOX1700=yyz2-c21u08 or yyz2-d30u08"; exit 2 ;; esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
fsay() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
mode=${1:?records, blocks or clips}; shift; rc=0
if [ $mode = records ] || [ $mode = blocks ]; then
  nomp4=(--exclude '*.mp4'); [ $mode = records ] || nomp4=()
  for l in "$@"; do
    mkdir -p $D/out/$l
    "${RS[@]}" --exclude '*.tmp*' --exclude 'frames/' --exclude 'pack/' --exclude 'noise/' --exclude '*.rows.npy' "${nomp4[@]}" \
      $BOX:$Q/out/$l/ $D/out/$l/ < /dev/null || { fsay "FAILED $mode of $l: rc=$?"; rc=1; }
  done
  exit $rc
fi
[ $mode = clips ] || { echo "records, blocks or clips"; exit 2; }
CS=${1:?case}; SEEDS=${2:?seeds a,b,c}; shift 2; SEEDS=${SEEDS//,/ }
sha() { "$CPU" sha256sum "$1" 2> /dev/null | grep -oE '^[0-9a-f]{64}' | head -n 1; }
for l in "$@"; do  # one connection a label, the labels side by side
  mkdir -p $D/out/$l/frames $D/out/$l/pack
  for s in $SEEDS; do
    c=$l-$CS-s$s; printf '%s\n' $c.mp4 $c.rows.npy frames/$c.audio.npy
    [ -n "${FETCH1700_SMALL:-}" ] || printf '%s\n' pack/$c.yuv.zst pack/$c.yuv.sha256
  done > $D/out/$l/fetch-$CS.list
  ( for try in 1 2 3; do
      "${RS[@]}" --ignore-missing-args --files-from=$D/out/$l/fetch-$CS.list $BOX:$Q/out/$l/ $D/out/$l/ < /dev/null && exit 0; sleep 20
    done; fsay "fetch $l: rsync failed 3 times" ) &
done
wait
if [ -n "${FETCH1700_SMALL:-}" ]; then
  for l in "$@"; do for s in $SEEDS; do
    c=$l-$CS-s$s; if [ -s $D/out/$l/$c.mp4 ] && [ -s $D/out/$l/$c.rows.npy ]; then fsay "ok $c (small files; the frames stay on $BOX)"; else fsay "FAILED $c: mp4 or latent rows not here"; rc=1; fi
  done; done
  exit $rc
fi
for l in "$@"; do
  for s in $SEEDS; do
    c=$l-$CS-s$s; y=$D/out/$l/frames/$c.yuv; z=$D/out/$l/pack/$c.yuv
    want=$(cut -c1-64 $z.sha256 2> /dev/null)
    [ ${#want} = 64 ] || { fsay "FAILED $c: no sha256 from the lane"; rc=1; continue; }
    if [ -s $y ] && [ "$(sha $y)" = "$want" ]; then fsay "ok $c (was there)"; continue; fi
    "$CPU" zstd -d -q -f $z.zst -o $y.part && mv -f $y.part $y
    if [ "$(sha $y)" = "$want" ]; then fsay "ok $c"; else fsay "FAILED frames $c"; rc=1; fi
  done
done
exit $rc
