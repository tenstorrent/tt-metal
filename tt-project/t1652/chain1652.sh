#!/bin/bash
# Task 1652 step 1, project host side: the two window-read jobs on yyz2-d30u08 (one per cell, 2 seeds each), then
# the table. Usage: ttp detach chain1652 --idle-ok "waits on the yyz2-d30u08 lane" -- <this file>
# Each job is one `ttp lock yyz2-d30u08` hold after `ttp occupancy yyz2-d30u08 --step test`: the lane's
# bin/job1637.sh (budget 570 s, it ends itself at its deadline; the ssh is cut at 600 s) with tasks/t1652-win.env,
# which loads in/hook1652.py. A busy lane (exit 75) is waited out here, 60 s a look, 90 looks at most; nothing is
# held while it waits. A finished job is in $D/chain1652.state and is not sent again by a relaunch.
# Exit: 0 both jobs ended 0 or 7 and the table is written; 13 a job failed; 75 the lane stayed busy; 90 occupancy.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
H=$(cd "$(dirname "$0")" && pwd); D=/home/smarton/fasth3/data/t1652; ST=$D/chain1652.state
A=yyz2-d30u08; LK=yyz2-d30u08; F=/mnt/raid/smarton/fasth3-d30u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[chain1652] $(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
mkdir -p $D/jobs $D/out || exit 3
trap 'exit 143' TERM
trap 'exit 130' INT
touch $ST

job() {  # <key> <label> <plan>: 0 done, 7 stopped on time, 75 busy, 90 occupancy, else failed
  local n=0 rc tag
  while :; do
    n=$((n + 1)); [ $n -le 90 ] || return 75
    tag=t1652-$1-$(TZ=America/Toronto date +%H%M%S)
    $TTP occupancy $A --step test > $D/jobs/$tag.occ 2>&1; rc=$?
    if [ $rc = 75 ]; then sleep 60; continue; fi
    [ $rc = 0 ] || { say "$tag: occupancy rc=$rc: $(tail -n 1 $D/jobs/$tag.occ | cut -c1-200)"; return 90; }
    $TTP lock $LK -- timeout -s TERM -k 5 600 $SSH -o ServerAliveInterval=30 $A $F/bin/job1637.sh flash $tag 570 $2 $3 t1652-win.env < /dev/null > $D/jobs/$tag.out 2>&1; rc=$?
    [ $rc = 75 ] || break
    [ $((n % 10)) != 1 ] || say "$1: the lane is busy (look $n)"
    sleep 60
  done
  say "$tag: rc=$rc: $(tail -n 1 $D/jobs/$tag.out | cut -c1-200)"
  rsync -a -m -e "$SSH" --include='*/' --include='*.json' --include='*.jsonl' --include='*.npz' --include='run.log' \
    --exclude='*' $A:$F/out/$2/ $D/out/$2/ || say "fetch $2: rsync rc=$?"
  rsync -a -e "$SSH" $A:$F/jobs/$tag/flash.log $D/jobs/$tag.flash.log || say "fetch log $tag: rsync rc=$?"
  echo "$1=$rc $tag" >> $ST
  return $rc
}

fail=0
for j in "t:win1652t:mos-n243-f6-t-s44,mos-n243-f6-t-s42" "e:win1652e:ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42"; do
  IFS=: read -r key label plan <<< "$j"
  if grep -qE "^$key=(0|7) " $ST; then say "$key: done already"; continue; fi
  job $key $label $plan; rc=$?
  case $rc in 0|7) ;; 75) say "CHAIN_BUSY $key"; exit 75 ;; 90) exit 90 ;; *) say "CHAIN_FAIL $key rc=$rc"; fail=13 ;; esac
done
$P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $H/win1652.py $D/out /home/smarton/fasth3/data/t1643/qkgain-1643.txt > $D/RESULT-win1652.txt 2>&1 || say "table: rc=$?"
tail -n 3 $D/RESULT-win1652.txt | cut -c1-400
exit $fail
