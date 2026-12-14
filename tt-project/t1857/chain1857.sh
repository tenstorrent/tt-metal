#!/bin/bash
# t1857 chain: cell B-fl, cell B-start, then the 6-forward try (arm s6) on A-fl. One broker job at a time on yyz2-d30u08
# through the kit's sender (submit, probe, collect). A job stopped on time (rc 7) is sent once more: clips resume.
# The picker is read before every send; its first box yyz2-c21u08 has no reference device weights and no room for them
# (52 G free, floor 150 GB), so the job goes to the next one, yyz2-d30u08.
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
    $S run yyz2-d30u08 1857 "$tag$n" 570 "$what" -- bash $T/t1857/box1857.sh "$cell" $arm
    rc=$?; echo "$(now) CHAIN $tag$n cell $cell rc $rc"
    [ "$rc" = 7 ] || return "$rc"
  done
  return 7
}
for job in "bfl B-fl t1857 cell B-fl tw + s7" "bst B-start t1857 cell B-start tw + s7" "afl6 A-fl t1857 cell A-fl s6 (6 forwards) s6"; do
  set -- $job; tag=$1; cell=$2; shift 2
  arm=""; [ "$tag" = afl6 ] && arm=s6
  what="$*"; [ -n "$arm" ] && what="${what% s6}"
  one "$tag" "$cell" "$what" $arm; rc=$?
  case $rc in 137|255|75|1) echo "$(now) CHAIN stops at $tag: rc $rc"; exit "$rc";; esac
done
echo "$(now) CHAIN done"
