#!/bin/bash
# Task 2040 on FastH3's ErosMax lane of yyz2-c21u08 :
#   bash chain2040-box.sh [j1 tries] [j2 tries] [j3 tries]     (launch: ttp detach t2040-box --step none --idle-ok ...)
# One job of this task at a time, each through tt-buddy's broker with templates/broker-box/send.sh (which runs
# device-lint.sh and `ttp occupancy` itself), 570 s, BROKER_BOX_QUIET=1 (timed clips). A job that ends with 7 (out of
# time: kernels of a new shape compile on its first try) is sent again as <job>-<next try>; its done-<cell> files skip
# what is finished. Jobs of tasks 2010, 2017 and 2019 that run or wait in the broker go first: this chain waits for them.
# After each job the rows, logs and exported clips come back to blx04 and the exports leave the box.
# Order: j1 (srv, small03, ssmall) -> gate per arm -> j2 (srv, scard) -> gate.
# T2040_ONLY=j3: only job j3 (srv 8 + 3, w73a 7 + 3, w63a 6 + 3, w82a 8 + 2) and its gates.
# The readers (sheets, flicker, background, VBench, rule lines, seconds) are not run here: they are run once the rows are in.
# Exit: 0 the jobs ran and their gates passed, 5 a gate missed, 6 a job failed, 7 a job not done in its tries,
# 75 the box cannot take a job now (no answer, HOLD, broker hold, room, chips), 3 the lane lacks the leaf.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
H=tt-project/t2040; B=yyz2-c21u08; L=/mnt/raid/smarton/fasth3-c21u08; D=/home/smarton/fasth3/data/t2040
SEND=tt-project/harness/templates/broker-box/send.sh
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
LEAF=cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln
NEED=206848 # MiB: 202 GiB free before a send (the job's own guard is 201 GiB)
export T2040_STAMP="yyz2-c21u08 $(TZ=America/Los_Angeles date +%m-%d) d6bd9cd803a3"
mkdir -p $D/out $D/box $H/broker
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*" | tee -a $D/box-chain.state; }
code() { sed -n '1s/^RC \([0-9]*\) .*/\1/p' $H/broker/$1.rec 2> /dev/null; }
box() { # one read: MiB free, chips, leaf folders, staging folders, HOLD files, broker hold, load1, jobs of tasks 2010/2017/2019 running or waiting
  local c="S=\$(tt-device-mcp status 2>&1); echo \$(df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9) \$(ls /sys/class/tenstorrent 2> /dev/null | wc -l) \$(ls -d $L/$LEAF/[!.]*/ 2> /dev/null | wc -l) \$(ls -d $L/$LEAF/.*.staging-* 2> /dev/null | wc -l) \$(ls -d $L/HOLD* /mnt/raid/smarton/HOLD* 2> /dev/null | wc -l) \$(echo \"\$S\" | grep -m1 ' hold ' | grep -c HELD) \$(cut -d' ' -f1 /proc/loadavg) \$(echo \"\$S\" | sed -n '/^RUNNING/,/^RECENT/p' | grep -c 'fasth3-c21u08/t20\\(10\\|17\\|19\\)/')"
  timeout 60 $SSH $B "$c" 2> /dev/null || { sleep 20; timeout 60 $SSH $B "$c" 2> /dev/null; }
}
OTHERS=0
pre() { # $1 tag -> 0 the box can take the job (OTHERS: jobs of tasks 2010/2017/2019 in the broker), 75 not now, 3 the lane lacks something
  local t=$1 r; r=$(box) || { say "$t: $B does not answer: not sent"; return 75; }
  set -- $r
  [ $# = 8 ] || { say "$t: the box read is not 8 fields ($r): not sent"; return 75; }
  say "$t pre: free $1 MiB, chips $2, leaf $3, staging $4, HOLD $5, broker hold $6, load1 $7, jobs of tasks 2010/2017/2019 in the broker $8"
  [ "$2" = 32 ] || { say "$t: $2 chips, not 32: not sent"; return 75; }
  { [ "$5" = 0 ] && [ "$6" = 0 ]; } || { say "$t: a HOLD file or a broker hold: not sent"; return 75; }
  [ "$1" -ge $NEED ] || { say "$t: $1 MiB free, under $NEED (202 GiB): not sent"; return 75; }
  { [ "$3" -ge 1 ] && [ "$4" = 0 ]; } || { say "$t: the v1t leaf is missing or a staging folder is left: not sent"; return 3; }
  OTHERS=$8
}
back() { # $1 job: its exports come here and leave the box, then the rows and logs; the QUIET rows of the lane beside them
  local job=$1 o=$D/out/$1 n
  mkdir -p $o
  rsync -a --remove-source-files --exclude='*.part.mp4' --include='clip-*.mp4' --include='ykeys-*.npy' --include='audio-*.npy' --exclude='*' -e "$SSH" $B:$L/t2040/out/$job/ $o/ || return 1
  rsync -a --delete --max-size=400m --exclude='check/' --exclude='clip-*' --exclude='ykeys-*' --exclude='audio-*' -e "$SSH" $B:$L/t2040/out/$job/ $o/ || return 1
  n=$(timeout 60 $SSH $B "ls $L/t2040/out/$job | grep -c '^\(clip\|ykeys\|audio\)-'; df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9; echo; grep -a 't2040\|2040' $L/quiet/rows.log 2> /dev/null | tail -n 40 > $L/t2040/quiet-rows.txt; wc -l < $L/t2040/quiet-rows.txt" | tr '\n' ' ')
  scp -q -o BatchMode=yes -o ConnectTimeout=30 $B:$L/t2040/quiet-rows.txt $D/box/quiet-rows.txt 2> /dev/null
  say "$job: copied to $o ($(ls $o | grep -c '^clip-.*mp4$') clips, $(grep -c . $o/clips.jsonl 2> /dev/null) clip rows here); exports left on the box, MiB free there, QUIET rows: $n"
}
runjob() { # $1 job, $2 tries, $3 what -> 0 done; 6, 7, 75 or 3 as in the head
  local job=$1 tries=$2 what=$3 n=0 tag c r w
  while :; do
    n=$((n + 1)); tag=$job-$n
    [ $n -le "$tries" ] || { say "$job: not done after $tries tries"; return 7; }
    [ ! -e $H/broker/$tag.skip ] || continue # a try that failed for a cause fixed since (the .skip file says which)
    r=$(code $tag)
    if [ -z "$r" ]; then
      if [ ! -s $H/broker/$tag.job ]; then # not sent yet: look at the box, let tasks 2010 and 2017 go first
        w=0
        while :; do
          pre $tag || return $?
          [ "$OTHERS" = 0 ] && break
          w=$((w + 1)); [ $w -le 40 ] || { say "$tag: jobs of tasks 2010/2017/2019 still in the broker after 40 min: not sent"; return 75; }
          sleep 60
        done
      fi
      BROKER_BOX_QUIET=1 $SEND run $B 2040 $tag 570 "$what" -- bash $L/t2040/job/run2040-box.sh 570 $tag >> $D/box/chain-$tag.log 2>&1
      c=$?; r=$(code $tag); c=${r:-$c}
    else
      c=$r
    fi
    say "$tag: code $c ($(sed -n '1p' $H/broker/$tag.rec 2> /dev/null | cut -c1-80))"
    back $job || { sleep 30; back $job; } || say "$tag: the copy back failed"
    case $c in 0) return 0 ;; 7) ;; 75) return 75 ;; *) return 6 ;; esac
  done
}
J1=${1:-4}; J2=${2:-3}; J3=${3:-3}; rc=0
gate() { # $1 job, $2 arm -> 0 and a gate-<job>-<arm>.ok file when the job ran what the arm names
  if python3 $H/gate2040.py $D/out/$1 $2 >> $D/box-chain.state 2>&1; then : > $D/gate-$1-$2.ok; else say "gate $1 $2 missed"; return 1; fi
}
if [ "${T2040_ONLY:-}" = j3 ]; then # the count of forwards (coordinator update 20:55 PST 12-16): one job with its as-served arm
  say "chain start, j3 only (tries $J3), stamp '$T2040_STAMP'"
  runjob j3 "$J3" "ErosMax web default 10 s: as served 8 + 3 against 7 + 3, 6 + 3 and 8 + 2 forwards, same noise"; c=$?
  if [ $c = 0 ]; then for a in w73a w63a w82a; do gate j3 $a || rc=5; done; else say "j3 ended with $c"; rc=$c; fi
  say "chain done rc=$rc"
  exit $rc
fi
say "chain start (tries $J1 $J2 $J3), stamp '$T2040_STAMP'"
runjob j1 "$J1" "ErosMax web default 10 s: as served against the card's 736x416 first pass and against Sol on small forwards 3-8, same noise"; c=$?
if [ $c = 0 ]; then
  for a in small03 ssmall; do gate j1 $a || rc=5; done
else say "j1 ended with $c"; rc=$c; fi
if [ $c = 0 ] || [ $c = 6 ] || [ $c = 7 ]; then # the box still takes jobs
  runjob j2 "$J2" "ErosMax web default 10 s: as served against the card's whole Sol wiring (small forwards 3-8 and the full forwards), same noise"; c=$?
  if [ $c = 0 ]; then gate j2 scard || { [ $rc != 0 ] || rc=5; }; else say "j2 ended with $c"; [ $rc != 0 ] || rc=$c; fi
fi
say "chain done rc=$rc"
exit $rc
