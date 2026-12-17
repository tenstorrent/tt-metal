#!/bin/bash
# Task 2028: the ErosMax fast pair of Harry's clip (fixed + bad, one model load) on the lane box yyz2-c21u08, sent
# through templates/broker-box/send.sh to that box's broker (lint, the box's occupancy check, at most 570 s, preemptable).
# After the job: the clips, sound and logs come back to blx04 and the lane's copies are removed (/mnt/raid is near its floor).
# If the lane cannot do it, the reason is written to $Q/pair-at-blx04: the blx04 chain (chain2028.sh J3) then takes the pair.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project; S=$P/harness/templates/broker-box/send.sh; TTP=$P/harness/bin/ttp; HRS=$P/harness/bin/fasth3-box-hours
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; QB=$T/t2028; Q=/home/smarton/fasth3/data/t2028; D=$Q/c21
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"; ST=v1t:fixed,bad:42; TREE=4f60c90b109a
export BROKER_BOX_STATE=$D/broker; mkdir -p $D/log $BROKER_BOX_STATE $Q/out/v1t
now() { TZ=America/Los_Angeles date +%H:%M:%S; }
step() { echo "$(now) PST $*" | tee -a $D/steps.log; }
have() { [ -e $Q/out/v1t/done-fixed-s42.json ] && [ -e $Q/out/v1t/done-bad-s42.json ]; }
fetch() {  # the job log, then the clips, sound and rows of the pair
  local i
  timeout 120 rsync -a -e "$SSH" $BOX:$QB/out/job-$1.log $D/log/ 2>/dev/null
  for i in 1 2 3 4 5; do
    timeout 200 rsync -a --exclude 'tree-*.txt' --exclude stop --exclude stopped --exclude done -e "$SSH" $BOX:$QB/out/v1t/ $Q/out/v1t/ && return 0
    sleep 15
  done
  return 1
}
toblx() { echo "$*" > $Q/pair-at-blx04.new && mv $Q/pair-at-blx04.new $Q/pair-at-blx04; step "pair handed to the blx04 chain: $*"; }
n=0; busy=0; fail=0
while ! have; do
  n=$((n + 1)); tag=c21-pair-$n
  [ $n -le 8 ] || { toblx "the lane box yyz2-c21u08 did not finish the ErosMax pair in 8 sends; the ErosMax files and the fix tree d9b4f57fe8db are on blx04."; break; }
  $S run $BOX 2028 $tag 570 "mallow harry ErosMax fast pair" -- bash $QB/job/run2028c.sh 570 $tag $ST > $D/log/$tag.send 2>&1; rc=$?
  w=0; while [ -e $BROKER_BOX_STATE/$tag.job ] && [ $w -lt 60 ]; do  # the run ended before the job did: collect again
    sleep 20; w=$((w + 1)); $S collect $BOX 2028 $tag "mallow harry ErosMax fast pair" >> $D/log/$tag.send 2>&1; rc=$?
  done
  id=$(cat $BROKER_BOX_STATE/$tag.job.last $BROKER_BOX_STATE/$tag.job 2>/dev/null | head -n 1)
  secs=$(sed -n 's/^RC [0-9]* SECONDS \([0-9]*\).*/\1/p' $BROKER_BOX_STATE/$tag.rec 2>/dev/null | tail -n 1)
  step "$tag: broker job ${id:-none} rc $rc seconds ${secs:-0}"
  if [ -z "$id" ]; then  # nothing was sent
    if [ $rc = 75 ]; then
      busy=$((busy + 1))
      [ $busy -le 6 ] || { toblx "the lane box yyz2-c21u08 took no job in 12 minutes ($(tail -n 1 $D/log/$tag.send | cut -c1-160)); the ErosMax files and the fix tree d9b4f57fe8db are on blx04."; break; }
      sleep 120; continue
    fi
    toblx "the send to the lane box yyz2-c21u08 was refused (rc $rc: $(tail -n 1 $D/log/$tag.send | cut -c1-160)); the ErosMax files and the fix tree d9b4f57fe8db are on blx04."; break
  fi
  grep -q "box-hours row was not written" $D/log/$tag.send && [ -n "$secs" ] && $HRS add $BOX 2028 $secs "mallow harry ErosMax fast pair, $tag (broker job $id, rc $rc)" > /dev/null 2>&1
  fetch $tag || step "$tag: the copy back failed"
  if have; then echo "$TREE $tag $id" > $Q/out/v1t/tree-fixed,bad.txt; fi
  $TTP note "t2028 lane job $tag on yyz2-c21u08: broker job $id rc $rc ($(ls $Q/out/v1t/done-*.json 2>/dev/null | wc -l) of 2 ErosMax clips back on blx04)" > /dev/null 2>&1 || true
  have && break
  case $rc in
    7|137|143) continue ;;  # stopped or preempted: the next send skips what is done
    75) if grep -q REFUSED $D/log/job-$tag.log 2>/dev/null; then
          toblx "the lane job refused: $(grep -m 1 REFUSED $D/log/job-$tag.log | cut -c1-160); the ErosMax files and the fix tree d9b4f57fe8db are on blx04."; break
        fi; sleep 120 ;;
    *) fail=$((fail + 1)); L=$(ls -t $Q/out/v1t/run-*.log 2>/dev/null | head -n 1)
       [ -z "$L" ] || { grep -n -m 1 -E "Error|FAILED|Traceback|refus" $L | cut -c1-300; tail -n 20 $L | cut -c1-300; } >> $D/steps.log
       [ $fail -lt 2 ] || { toblx "the ErosMax pair failed twice on the lane box yyz2-c21u08 (rc $rc); the ErosMax files and the fix tree d9b4f57fe8db are on blx04."; break; } ;;
  esac
done
if have; then  # the lane keeps no clip or sound of ours
  timeout 60 $SSH -n $BOX "rm -rf $QB/out/v1t $QB/tmp && df -BG --output=avail $T | tail -n 1" > $D/log/clean.txt 2>&1 && step "lane copies removed, $(tr -d ' \n' < $D/log/clean.txt) free" || step "lane copies not removed"
fi
step "lane chain end"
touch $Q/c21.done
