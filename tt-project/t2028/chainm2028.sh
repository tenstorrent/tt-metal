#!/bin/bash
# Task 2028: LightX2V 4, HyperFlow 8 and HyperFlow Flash 6 of Harry's clip on the lane box yyz2-c21u08 (its weights and
# weight cache hold all three), one broker job with three model loads, sent through templates/broker-box/send.sh
# (lint, the box's occupancy check, at most 570 s, preemptable). Coordinator update of 17:23 PST 12-16: blx04 is held by
# a live stream, so these arms do not wait for it. The blx04 chain (chain2028.sh) keeps them in its jobs and skips
# every clip that is back, so nothing here hands work to it.
# After each job the clips, sound and logs come back to a staging folder on blx04 and are installed in out/<model>/
# unless blx04 made that clip first; at the end the lane's copies are removed (/mnt/raid is near its floor).
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project; S=$P/harness/templates/broker-box/send.sh; TTP=$P/harness/bin/ttp; HRS=$P/harness/bin/fasth3-box-hours
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; QB=$T/t2028; Q=/home/smarton/fasth3/data/t2028; D=$Q/c21m
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"; TREE=4f60c90b109a; WHAT="mallow harry LightX2V, HyperFlow, Flash"
PAIRS="lx:lx4 hf:hf8 fl:fl6"
export BROKER_BOX_STATE=$D/broker; mkdir -p $D/log $D/back $BROKER_BOX_STATE
now() { TZ=America/Los_Angeles date +%H:%M:%S; }
step() { echo "$(now) PST $*" | tee -a $D/steps.log; }
count() { local p n=0; for p in $PAIRS; do [ -e $Q/out/${p%%:*}/done-${p#*:}-s42.json ] && n=$((n + 1)); done; echo $n; }
have() { [ "$(count)" = 3 ]; }
stages() { local p o=; for p in $PAIRS; do [ -e $Q/out/${p%%:*}/done-${p#*:}-s42.json ] || o="$o ${p%%:*}:${p#*:}:42"; done; echo $o; }
fetch() {  # <tag> <broker id>: the job log, then each model's clips, sound and rows; installed unless blx04 has the clip
  local p m a i ok
  timeout 120 rsync -a -e "$SSH" $BOX:$QB/out/job-$1.log $D/log/ 2>/dev/null
  for p in $PAIRS; do
    m=${p%%:*}; a=${p#*:}
    [ -e $Q/out/$m/done-$a-s42.json ] && continue
    ok=1; for i in 1 2 3; do
      timeout 200 rsync -a --exclude 'tree-*.txt' --exclude stop --exclude stopped --exclude done --exclude floor -e "$SSH" $BOX:$QB/out/$m/ $D/back/$m/ 2>/dev/null && { ok=0; break; }
      timeout 20 $SSH -n $BOX "test -d $QB/out/$m" || break  # the stage did not run
      sleep 15
    done
    [ $ok = 0 ] || continue
    mkdir -p $Q/out/$m; cp -p $D/back/$m/run-*.log $Q/out/$m/ 2>/dev/null
    [ -e $D/back/$m/done-$a-s42.json ] || continue
    if [ -e $Q/out/$m/done-$a-s42.json ]; then step "$m: blx04 has $a already, the lane's clip stays in $D/back/$m"; continue; fi
    cp -p $D/back/$m/audio-$a-s42.npy $D/back/$m/clip-$a-s42.mp4 $Q/out/$m/ && cat $D/back/$m/rows.jsonl >> $Q/out/$m/rows.jsonl \
      && echo "$TREE $1 $2" > $Q/out/$m/tree-$a.txt && cp -p $D/back/$m/done-$a-s42.json $Q/out/$m/ && step "$m: $a installed from the lane (tree $TREE, job $2)"
  done
}
n=0; busy=0; fail=0
while ! have; do
  n=$((n + 1)); tag=c21-rest-$n; ST=$(stages)
  [ $n -le 8 ] || { step "8 sends used: the rest stays with the blx04 chain"; break; }
  $S run $BOX 2028 $tag 570 "$WHAT" -- bash $QB/job/run2028m.sh 570 $tag $ST > $D/log/$tag.send 2>&1; rc=$?
  w=0; while [ -e $BROKER_BOX_STATE/$tag.job ] && [ $w -lt 90 ]; do  # the run ended before the job did: collect again
    sleep 20; w=$((w + 1)); $S collect $BOX 2028 $tag "$WHAT" >> $D/log/$tag.send 2>&1; rc=$?
  done
  id=$(cat $BROKER_BOX_STATE/$tag.job.last $BROKER_BOX_STATE/$tag.job 2>/dev/null | head -n 1)
  secs=$(sed -n 's/^RC [0-9]* SECONDS \([0-9]*\).*/\1/p' $BROKER_BOX_STATE/$tag.rec 2>/dev/null | tail -n 1)
  step "$tag ($ST): broker job ${id:-none} rc $rc seconds ${secs:-0}"
  if [ -z "$id" ]; then  # nothing was sent
    if [ $rc = 75 ]; then
      busy=$((busy + 1)); [ $busy -le 10 ] || { step "the lane took no job in 20 minutes ($(tail -n 1 $D/log/$tag.send | cut -c1-160)): the rest stays with the blx04 chain"; break; }
      n=$((n - 1)); sleep 120; continue
    fi
    step "the send was refused (rc $rc: $(tail -n 1 $D/log/$tag.send | cut -c1-160)): the rest stays with the blx04 chain"; break
  fi
  grep -q "box-hours row was not written" $D/log/$tag.send && [ -n "$secs" ] && $HRS add $BOX 2028 $secs "$WHAT, $tag (broker job $id, rc $rc)" > /dev/null 2>&1
  fetch $tag $id
  $TTP note "t2028 lane job $tag on yyz2-c21u08: broker job $id rc $rc ($(count) of 3 clips (LightX2V 4, HyperFlow 8, Flash 6) on blx04)" > /dev/null 2>&1 || true
  have && break
  case $rc in
    7|137|143) continue ;;  # stopped or preempted: the next send skips what is done
    75) if grep -q REFUSED $D/log/job-$tag.log 2>/dev/null; then step "the lane job refused: $(grep -m 1 REFUSED $D/log/job-$tag.log | cut -c1-200)"; break; fi; sleep 120 ;;
    *) fail=$((fail + 1)); grep -h -E "failed|REFUSED|removed" $D/log/job-$tag.log 2>/dev/null | cut -c1-300 >> $D/steps.log
       for L in $(ls -t $D/back/*/run-*.log 2>/dev/null | head -n 3); do { echo "== $L"; grep -n -m 1 -E "Error|FAILED|Traceback|refus" $L | cut -c1-300; tail -n 20 $L | cut -c1-300; } >> $D/fail-$tag.txt; done
       [ $fail -lt 2 ] || { step "two failed jobs on the lane (rc $rc): the rest stays with the blx04 chain"; break; } ;;
  esac
done
timeout 60 $SSH -n $BOX "rm -rf $QB/out/lx $QB/out/hf $QB/out/fl $QB/tmp && df -BG --output=avail $T | tail -n 1" > $D/log/clean.txt 2>&1 && step "lane copies removed, $(tr -d ' \n' < $D/log/clean.txt) free" || step "lane copies not removed"
step "lane chain end, $(count) of 3 clips"
touch $Q/c21m.done
