#!/bin/bash
# Task 1936 chain d for yyz2-c21u08 (a broker box with no users), order of 15:22 PST 12-15 (message id 6373), point 4:
# after the leaf and warm jobs (chain1936c.sh, done 15:26 PST) the base of this box, then speed-off split into its
# three parts, each alone with everything else as served: the VAE tile overlap 64 (c21sov.env), the hifi4 math
# (c21soh.env), accurate (c21soa.env). The keys of the math and of accurate are read when the model is built, so each
# part is a job of plan base in a folder of its own (labels c21sov, c21soh, c21soa), read against the base job's
# clips (label c21a: same tree, same noise, same box). These are the timing jobs on a box without users: each is sent
# with the kit's quiet option (BROKER_BOX_QUIET=1: FastH3's own CPU renders on the box stop for the job and go on
# after it). Everything else as chain1936c.sh: tt-buddy's broker through the kit's sender only (-t 600, preemptable,
# body 570 s), no direct device job, no lock of our own; no new job after 21:30 PST (broker upgrade at 22:00 PST).
# Detached: ttp detach t1936-c21d --idle-ok "waits on the yyz2-c21u08 broker" --step none -- tt-project/t1936/chain1936d.sh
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
      BROKER_BOX_QUIET=${QUIET:-1} $S run $BOX 1936 $tag 570 "$what" -- bash $QB/bin/job1936c.sh $label $plan $envf > $C/log/$tag.send 2>&1; rc=$?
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
say "chain1936d starts: box $BOX, job folder $QB, quiet option ${QUIET:-1}"
[ -e $C/step-c21w.done ] || { say "the leaf and warm step is not done: nothing sent"; exit 2; }
# update of 15:35 PST: the base with noise-lo, noise-hi and upscale-plain first, all nine clips here (for these three
# arms the one-box rule is lifted; clips are named by box), then the three parts
job c21d c21a base,noise-lo,noise-hi,upscale-plain c21.env 8 "ErosMax fast base and arms noise-lo, noise-hi, upscale-plain, seeds 42-44 (task 1936)"; rc=$?
say "STEP_END base and three arms rc $rc"; [ "$rc" = 0 ] || exit "$rc"
all=0
for p in "c21v c21sov VAE tile overlap 64" "c21h c21soh the hifi4 math" "c21x c21soa accurate"; do
  set -- $p; pre=$1; label=$2; shift 2
  job $pre $label base $label.env 5 "ErosMax fast with speed-off part: $* alone, seeds 42-44, timing rows (task 1936)"; rc=$?
  say "STEP_END $label ($*) rc $rc"
  case $rc in 0) ;; 7) all=7 ;; *) exit "$rc" ;; esac
done
# the raw low-step file (40 G, this task's own, needed at every load) goes once every step here has its clips:
# the disk is under the 200 G free its owner ordered (updates of 15:00 and 15:35 PST)
if [ "$all" = 0 ]; then
  r=$(timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=20 $BOX "rm -f /mnt/raid/smarton/fasth3-t1936/v1t.safetensors; df -BG --output=avail /mnt/raid | tail -n 1" 2>&1 | tail -n 1 | tr -d " ")
  say "RAW_REMOVED the raw low-step file of this task on $BOX; /mnt/raid free: $r"
  $P/harness/bin/ttp progress report result --key c21-raw-removed "yyz2-c21u08: every step has its clips, raw low-step file removed, /mnt/raid free $r" > /dev/null 2>&1
else say "RAW_KEPT a part did not end in its jobs: the raw low-step file stays for its next job"; fi
say "CHAIN done"
