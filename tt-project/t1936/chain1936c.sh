#!/bin/bash
# Task 1936 chain for yyz2-c21u08 (a broker box with no users; orders of 14:40 and 14:45 PST 12-15): the converted
# ErosMax leaf and the warm pass, then the arms no other box has sent a job for (claim1936.sh: one box per arm). Each
# device job goes through the kit's sender (templates/broker-box/send.sh: lint, submit, probe, collect) to tt-buddy's
# broker: -t 600, preemptable, body 570 s; no direct device job, no lock of our own. A job stopped on time (rc 7) is
# sent again under a new tag; clips resume. After each job the small files come to the project host with ttp copy
# rsync (never frames-*.npy), the folder is linked where the watcher t1936-meas2 measures it, and em4_1936.py adds
# the exported clips to the owner's agent's folder em4.
# Detached: ttp detach t1936-c21 --idle-ok "waits on the yyz2-c21u08 broker" --step none -- tt-project/t1936/chain1936c.sh
# A second start adopts the job in flight (send.sh adopts <tag>.job) and skips steps whose done file exists.
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project; S=$P/harness/templates/broker-box/send.sh; K=$P/t1936; O=$K/broker
BOX=yyz2-c21u08; QB=/mnt/raid/smarton/fasth3-c21u08/t1936
D=/home/smarton/fasth3/data/t1936; C=$D/c21; OML=${OML:-$P/state/runs/7694/t1936-f302i.log}
mkdir -p $C/out $C/log $O || exit 2
now() { TZ=America/Los_Angeles date +'%H:%M:%S PST'; }
say() { echo "$(now) $*"; }
pull() {  # pull <label>: the small files of a label, then the watcher's link and em4
  local label=$1
  mkdir -p $C/out/$label
  timeout 1500 $P/harness/bin/ttp copy -- rsync -a --timeout=120 --include=rows.jsonl --include=setup.jsonl \
    --include='done-*.json' --include='post-*.ok' --include='*-k25.mp4' --include='*-u00.mp4' --include='*-rawwin.mp4' \
    --include=built --include=warm-done --include=done --include=stopped --exclude='*' \
    $BOX:$QB/out/$label/ $C/out/$label/ > $C/log/pull-$label.log 2>&1
  say "PULL $label rc $?: $(ls $C/out/$label 2> /dev/null | grep -c 'k25.mp4$') exported clips here"
  case $label in c21) ;; *) [ -e $D/f302/out/c21-$label ] || ln -s $C/out/$label $D/f302/out/c21-$label ;; esac
  python3 $K/em4_1936.py >> $C/em4.log 2>&1 || say "EM4 rc $? (see $C/em4.log)"
}
late() { [ "$(TZ=America/Los_Angeles date +%H%M)" -ge ${LATE:-2130} ]; }   # tt-buddy upgrades this broker from 22:00 PST 12-15
job() {  # job <tag prefix> <label> <plan> <env file> <most sends> <what>: sends until the plan is done
  local pre=$1 label=$2 plan=$3 envf=$4 max=$5 what=$6 n tag rc busy=0
  [ -e $C/step-$pre.done ] && { say "STEP $pre was done by an earlier start"; return 0; }
  for n in $(seq 1 $max); do
    tag=$pre$n
    [ -e $O/$tag.job.last ] && [ ! -e $O/$tag.job ] && continue   # collected by an earlier start
    if [ ! -e $O/$tag.job ] && late; then say "LATE: no new job is sent after 21:30 PST (broker upgrade at 22:00 PST); $tag not sent"; return 76; fi
    while :; do
      $S run $BOX 1936 $tag 570 "$what" -- bash $QB/bin/job1936c.sh $label $plan $envf > $C/log/$tag.send 2>&1; rc=$?
      if [ "$rc" = 75 ] && [ -e $O/$tag.job ]; then say "$tag still waits or runs at the broker: probing on"; continue; fi
      break
    done
    say "CHAIN $tag label $label plan $plan rc $rc: $(grep -aE 'RESULT|refused|RC [0-9]+ SECONDS' $C/log/$tag.send | tail -n 2 | tr '\n' ';' | cut -c1-300)"
    grep -aE 'T1205 clip|T1205 warm|leaf built|T1205 load' $C/log/$tag.send | tail -n 12 | cut -c1-200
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
sent_om() {  # sent_om <arm>: has the om-f3-gbh02 chain sent a job whose plan holds the arm, or collected a clip of it?
  grep -qE "\(step [a-z], job [0-9]+, plan ([a-z0-9-]+,)*$1(,[a-z0-9-]+)*\) sent" $OML 2> /dev/null && return 0
  ls $D/f302/out/t1936*/done-$1-s*.json $D/f302/out/t1936*/$1-s*-k25.mp4 > /dev/null 2>&1
}
take() {  # take <arm>...: an arm om-f3-gbh02 holds in claims.txt and never sent a job for moves to this box (the file's
  # own rule: only by an edit of that file, and only while its box has rendered no clip of it). Never from blx04.
  local a took=
  exec 8>> $D/claims.txt.lock; flock -w 20 8 || { exec 8>&-; return 1; }
  for a; do
    grep -q "^$a om-f3-gbh02 " $D/claims.txt || continue
    sent_om $a && continue
    sed -i -E "s/^$a om-f3-gbh02 .*/$a $BOX $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') (moved from om-f3-gbh02, which had sent no job for it)/" $D/claims.txt
    took="$took $a"
  done
  exec 8>&-
  [ -n "$took" ] || return 0
  say "TAKE$took: moved to $BOX in claims.txt; 100 s for a job om-f3-gbh02 had claimed just before"
  sleep 100
  exec 8>> $D/claims.txt.lock; flock -w 20 8 || { exec 8>&-; return 1; }
  for a in $took; do
    sent_om $a || continue
    sed -i -E "s/^$a $BOX .*/$a om-f3-gbh02 $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') (back: its job was sent as this box took it)/" $D/claims.txt
    say "TAKE $a goes back to om-f3-gbh02: it sent its job"
  done
  exec 8>&-
}
say "chain1936c starts: box $BOX, job folder $QB"
job c21w c21 build,warm c21b.env 8 "ErosMax fast: the converted leaf and the warm pass (task 1936)"; rc=$?
[ "$rc" = 0 ] || { say "CHAIN stops at the leaf and warm step: rc $rc"; exit "$rc"; }
say "STEP_END w: leaf built and kernels warm"
# the arms: candidates are the ones om-f3-gbh02 has not sent (its step c); the arms of blx04 stay blx04's
# $C/arms.txt (one line, arm names joined by commas) names them when it exists at this point: written by the task's run
# once the first rows say which follow-up arms are worth a job here; the driver staged on the box must know each name.
CAND=$(head -n 1 $C/arms.txt 2> /dev/null | tr -cd 'a-z0-9,-'); CAND=${CAND:-noise-lo,noise-hi,upscale-plain}
take ${CAND//,/ }
plan=$($K/claim1936.sh $BOX base,$CAND)
case $plan in
  ''|base) say "STEP_SKIP arms: every candidate ($CAND) is another box's by claims.txt" ;;
  *) job c21a c21a "$plan" c21.env 6 "ErosMax fast aliasing arms $plan, seeds 42-44 (task 1936)"; rc=$?
     say "STEP_END arms plan $plan rc $rc"
     [ "$rc" = 0 ] || exit "$rc" ;;
esac
say "CHAIN done"
