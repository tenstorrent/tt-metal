#!/bin/bash
# tt-project/t1906/chain1906.sh [job ...]: the blx04 side of task 1906's timing jobs on yyz2-d30u08, one after the other
# through the broker kit (templates/broker-box/send.sh run, BROKER_BOX_QUIET=1). Each job runs both device parameter
# sets (box/r1906.sh). Before each send it waits while a job of task 1891 or task 1895 runs or waits on the box
# (message id 5963). A job that ends neither 0 nor 7 (stopped on time, rows kept) ends the chain: no second job is
# sent after a failed or hung one.
# Under `ttp detach --step none t1906-chain --idle-ok "waits on the yyz2-d30u08 broker" -- bash <this>`.
set -u
H=/home/smarton/fasth3/tt-metal/tt-project/harness BOX=yyz2-d30u08 R=/mnt/raid/smarton/fasth3-d30u08/t1906/r1906.sh
held() { # 0 while a job of task 1891 or 1895 runs or waits there, 1 when none, 2 no answer
  local s
  s=$(timeout 25 ssh -n -o BatchMode=yes -o ConnectTimeout=12 $BOX "tt-device-mcp status" 2> /dev/null) || return 2
  echo "$s" | sed '/^RECENT/,$d' | grep -q -E 't(1891|1895)/' && return 0
  return 1
}
[ $# -gt 0 ] || set -- fl2 er2 vo2
for job in "$@"; do
  case $job in
    fl*) args="plan-flash.json fl flash" what="Flash Fast first + last, both device sets" ;;
    er*) args="plan-eros.json fl erosmax" what="ErosMax stream recipe, both device sets" ;;
    vo*) args="plan-voice.json ref lightx2v" what="LightX2V first + last + voice, both device sets" ;;
    *) echo "chain1906: job $job: fl*, er* or vo*"; exit 2 ;;
  esac
  n=0
  while held; c=$?; [ $c -ne 1 ]; do
    n=$((n + 1))
    [ $n -le 60 ] || { echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): the box stayed held or silent for an hour before $job: nothing sent"; exit 75; }
    [ $((n % 5)) -ne 1 ] || echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): waiting before $job (code $c: 0 a job of task 1891 or 1895 is there, 2 no answer)"
    sleep 60
  done
  echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): sending $job ($what)"
  BROKER_BOX_QUIET=1 "$H/templates/broker-box/send.sh" run $BOX 1906 "$job" 570 "$what" -- bash $R "$job" $args
  rc=$?
  echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): $job ended with code $rc"
  case $rc in 0 | 7) ;; *) echo "chain1906: $job ended $rc (not 0, not 7 = stopped on time): the chain stops here"; exit $rc ;; esac
done
echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): all jobs ended 0"
