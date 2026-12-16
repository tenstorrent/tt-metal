#!/bin/bash
# Task 1940: the device jobs on yyz2-c21u08 through tt-buddy's broker with the kit (templates/broker-box/send.sh), after
# task 1936's chain1936d.sh. Job a: ErosMax fast base seed 42, 243 frames, latent saves on (its clip must hash as task
# 1936's base clip of this box, 3ee162098ec44705). Job b: the same at 121 frames (the 5 s twin). Each label is pulled
# to /home/smarton/fasth3/data/t1940/c21/out/<label> (clips, rows, the saved latents). No new job after 21:30 PST.
# Job c: job a again (one send) with the small pass's rows saved after forwards 1 and 2 (step-NN-before<i>-*.npy).
# Launch: ttp detach t1940-c21 --idle-ok "waits on the yyz2-c21u08 broker" --step none -- tt-project/t1940/chain1940.sh
# Steps other than "a b": as arguments, e.g. `chain1940.sh c` (detach name t1940-c21c).
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project; S=$P/harness/templates/broker-box/send.sh; K=$P/t1940; O=$K/broker
BOX=yyz2-c21u08; QB=/mnt/raid/smarton/fasth3-c21u08/t1940; RAW=/mnt/raid/smarton/fasth3-t1936/v1t.safetensors
D=/home/smarton/fasth3/data/t1940; C=$D/c21
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
mkdir -p $C/out $C/log $O || exit 2
now() { TZ=America/Los_Angeles date +'%H:%M:%S PST'; }
say() { echo "$(now) $*"; }
pull() {  # pull <label>: clips, rows and the saved latents of a label
  local label=$1
  mkdir -p $C/out/$label
  timeout 600 $P/harness/bin/ttp copy -- rsync -a --timeout=120 --include=rows.jsonl --include=setup.jsonl \
    --include='done-*.json' --include='post-*.ok' --include='*-k25.mp4' --include='*-u00.mp4' --include='*-rawwin.mp4' \
    --exclude='*' $BOX:$QB/out/$label/ $C/out/$label/ > $C/log/pull-$label.log 2>&1
  say "PULL $label rc $?: $(ls $C/out/$label 2> /dev/null | grep -c 'k25.mp4$') exported clips here; sha $(grep -ho '"sha": "[0-9a-f]*"' $C/out/$label/done-*.json 2> /dev/null | tr '\n' ' ')"
  local t0=$(date +%s)
  timeout 2400 $P/harness/bin/ttp copy -- rsync -a --partial --timeout=180 $BOX:$QB/out/$label/lat/ $C/out/$label/lat/ > $C/log/pull-lat-$label.log 2>&1
  say "PULL-LAT $label rc $?: $(find $C/out/$label/lat -name '*.npy' 2> /dev/null | wc -l) tensors, $(timeout 20 du -sxm $C/out/$label/lat 2> /dev/null | cut -f1) MB in $(($(date +%s) - t0)) s"
}
late() { [ "$(TZ=America/Los_Angeles date +%H%M)" -ge ${LATE:-2130} ]; }   # tt-buddy upgrades this broker from 22:00 PST 12-15
job() {  # job <tag prefix> <label> <plan> <env file> <most sends> <what>: sends until the plan is done
  local pre=$1 label=$2 plan=$3 envf=$4 max=$5 what=$6 n tag rc busy=0 secs
  [ -e $C/step-$pre.done ] && { say "STEP $pre was done by an earlier start"; return 0; }
  for n in $(seq 1 $max); do
    tag=$pre$n
    [ -e $O/$tag.job.last ] && [ ! -e $O/$tag.job ] && continue   # collected by an earlier start
    if [ ! -e $O/$tag.job ] && late; then say "LATE: no new job is sent after 21:30 PST (broker upgrade at 22:00 PST); $tag not sent"; return 76; fi
    while :; do
      BROKER_BOX_QUIET=0 $S run $BOX 1940 $tag 570 "$what" -- bash $QB/bin/job1940c.sh $label $plan $envf > $C/log/$tag.send 2>&1; rc=$?
      if [ "$rc" = 75 ] && [ -e $O/$tag.job ]; then say "$tag still waits or runs at the broker: probing on"; continue; fi
      break
    done
    say "CHAIN $tag label $label plan $plan rc $rc: $(grep -aE 'RESULT|refused|RC [0-9]+ SECONDS' $C/log/$tag.send | tail -n 2 | tr '\n' ';' | cut -c1-300)"
    grep -aE 'T1205 clip|T1205 warm|leaf built|T1205 load|T1940 ' $C/log/$tag.send | tail -n 12 | cut -c1-200
    secs=$(grep -aoE 'RC [0-9]+ SECONDS [0-9]+' $C/log/$tag.send | tail -n 1 | awk '{print $4}')
    [ -n "$secs" ] && $P/harness/bin/fasth3-box-hours add $BOX 1940 $secs "$what ($tag)" > /dev/null 2>&1
    $P/harness/bin/ttp progress report result --key c21-$tag "yyz2-c21u08 job $tag ($label, $plan) rc $rc: $(grep -aE 'RESULT' $C/log/$tag.send | tail -n 1 | cut -c1-160)" > /dev/null 2>&1
    case $rc in
      0) pull $label; date +%s > $C/step-$pre.done; return 0 ;;
      7) pull $label ;;
      75) busy=$((busy + 1)); [ $busy -le 10 ] || return 75; sleep 120 ;;
      *) pull $label; return $rc ;;
    esac
  done
  return 7
}
[ $# -gt 0 ] && STEPS="$*"
say "chain1940 starts: box $BOX, job folder $QB, steps ${STEPS:-a b}"
for i in $(seq 1 40); do   # the raw low-step file (re-fetched by t1940-getraw) must be whole before a load
  $SSH $BOX "test -s $RAW" 2> /dev/null && break
  [ $i = 40 ] && { say "RAW the raw file is not at $RAW after 20 min: nothing sent"; exit 3; }
  sleep 30
done
say "RAW file present"
for step in ${STEPS:-a b}; do
  case $step in
    a) job a s42a base s42.env 3 "ErosMax fast base seed 42, 10 s, with latent saves (task 1940)"; rc=$? ;;
    b) job b s42f121 base s42f121.env 3 "ErosMax fast base seed 42, 5 s twin (121 frames), with latent saves (task 1940)"; rc=$? ;;
    c) job c s42c base s42.env 1 "ErosMax fast base seed 42, 10 s, per-forward latents of the small pass (task 1940)"; rc=$? ;;
    *) say "unknown step $step"; rc=2 ;;
  esac
  say "STEP $step rc $rc"
  [ "$rc" = 0 ] || [ "$rc" = 7 ] || break
done
say "CHAIN END rc ${rc:-0}"
