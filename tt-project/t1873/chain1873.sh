#!/bin/bash
# t1873 chain (task 1857's chain1857.sh, names changed, one item): cell B-fl of scene B with the still-camera prompt, arm tw
# then arm s7, seeds 42-44; if room is left the s7 process adds one clip of cell B-start on seed 42 (drive1873.py).
# One broker job on yyz2-d30u08 through the kit's sender (submit, probe, collect). A job stopped on time (rc 7) is sent
# once more: clips resume, and the added clip is never a reason for it.
cd /home/smarton/fasth3/tt-metal || exit 2
S=tt-project/harness/templates/broker-box/send.sh
T=/mnt/raid/smarton/fasth3-d30u08
now() { TZ=America/Los_Angeles date +'%H:%M:%S PST'; }
one() { # tag cell what [arm]
  local tag=$1 cell=$2 what=$3 arm=$4 n rc
  for n in a b; do
    echo "$(now) picker: $(/home/smarton/tt-buddy-work/tt-project/harness/bin/beanfield-pick 2>&1 | tail -n 1)"
    if timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 yyz2-d30u08 "test -e $T/HOLD || test -e $T/NOT-USABLE"; then
      echo "$(now) HOLD or NOT-USABLE on the lane: nothing sent"; return 75
    fi
    $S run yyz2-d30u08 1873 "$tag$n" 570 "$what" -- bash $T/t1873/box1873.sh "$cell" $arm
    rc=$?; echo "$(now) CHAIN $tag$n cell $cell rc $rc"
    [ "$rc" = 7 ] || return "$rc"
  done
  return 7
}
one bfl B-fl "t1873 scene B, still-camera prompt, cell B-fl tw + s7"; rc=$?
case $rc in 0) ;; *) echo "$(now) CHAIN stops at bfl: rc $rc"; exit "$rc";; esac
echo "$(now) CHAIN done"
