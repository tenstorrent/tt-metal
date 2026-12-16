#!/bin/bash
# Task 1942 chain for yyz2-c21u08 (broker box, no users): bash chain1942c.sh <name> <step>...
# a step is <tag prefix>:<command on the box, no spaces in words, after the kit's job.sh>:<most sends>:<what>
#   e.g. build:bash,/mnt/raid/smarton/fasth3-c21u08/t1942/bin/job1942c.sh,build,build,c21b.env:8:leaf build
# Each send goes through the kit's sender (templates/broker-box/send.sh) to tt-buddy's broker: -t 600, preemptable, body 570 s.
# A job stopped on time (rc 7) is sent again under a new tag. Detached: ttp detach <name> --idle-ok "waits on the yyz2-c21u08 broker" --step none
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project; S=$P/harness/templates/broker-box/send.sh
BOX=yyz2-c21u08; D=/home/smarton/fasth3/data/t1942/c21
export BROKER_BOX_STATE=$D/broker; mkdir -p $D/log $BROKER_BOX_STATE
NAME=${1:?name}; shift
say() { echo "$(TZ=America/Los_Angeles date +'%H:%M:%S PST') $*"; }
for step in "$@"; do
  IFS=: read -r pre cmd max what <<< "$step"; cmd=${cmd//,/ }
  [ -e $D/step-$pre.done ] && { say "STEP $pre done earlier"; continue; }
  busy=0; ok=
  for n in $(seq 1 $max); do
    tag=$NAME-$pre$n
    [ -e $BROKER_BOX_STATE/$tag.job.last ] && [ ! -e $BROKER_BOX_STATE/$tag.job ] && continue
    while :; do
      $S run $BOX 1942 $tag 570 "$what" -- $cmd > $D/log/$tag.send 2>&1; rc=$?
      if [ "$rc" = 75 ] && [ -e $BROKER_BOX_STATE/$tag.job ]; then say "$tag waits at the broker: probing on"; continue; fi
      break
    done
    say "CHAIN $tag rc $rc: $(grep -aE 'RESULT|refused|RC [0-9]+ SECONDS' $D/log/$tag.send | tail -n 2 | tr '\n' ';' | cut -c1-300)"
    grep -aE 'T1205 clip|T1205 warm|leaf built|T1205 load|T1942' $D/log/$tag.send | tail -n 12 | cut -c1-200
    ttp progress report result --key c21-$tag "yyz2-c21u08 job $tag ($pre) rc $rc: $(grep -aE 'RESULT' $D/log/$tag.send | tail -n 1 | cut -c1-160)" > /dev/null 2>&1
    case $rc in
      0) date +%s > $D/step-$pre.done; ok=0; break ;;
      7) ;;
      75) busy=$((busy + 1)); [ $busy -le 10 ] || exit 75; sleep 120 ;;
      *) exit $rc ;;
    esac
  done
  [ "$ok" = 0 ] || { say "STEP $pre not done after $max sends"; exit 7; }
  say "STEP_END $pre"
done
say "CHAIN done"
