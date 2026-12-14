#!/bin/bash
# tt-project/t1906/chain1906.sh [job ...]: the blx04 side of task 1906's timing jobs on yyz2-d30u08, one after the other
# through the broker kit (templates/broker-box/send.sh run, BROKER_BOX_QUIET=1). Each job runs both device parameter
# sets (box/r1906.sh). Before each send it waits while a job of task 1891, 1895 or 1908 runs or waits on the box
# (message ids 5963 and 6005), and while task 1908's first answers are not out (box order of message id 6005: the hold
# is over once a progress.md has a `ROWS set-up dependence scope:` line). A job that ends neither 0 nor 7 (stopped on
# time, rows kept) ends the chain: no second job is sent after a failed or hung one.
# Under `ttp detach --step none t1906-chain --idle-ok "waits on the yyz2-d30u08 broker" -- bash <this>`.
set -u
H=/home/smarton/fasth3/tt-metal/tt-project/harness BOX=yyz2-d30u08 R=/mnt/raid/smarton/fasth3-d30u08/t1906/r1906.sh
held() { # 0 while a job of task 1891, 1895 or 1908 runs or waits there, 3 while task 1908's first answers are not out, 1 when free, 2 no answer
  local s
  grep -lqE '^[0-9:]+ PST ROWS set-up dependence scope:' "${H%/harness}"/state/runs/*/progress.md 2> /dev/null || return 3
  s=$(timeout 25 ssh -n -o BatchMode=yes -o ConnectTimeout=12 $BOX "tt-device-mcp status" 2> /dev/null) || return 2
  echo "$s" | sed '/^RECENT/,$d' | grep -q -E 't(1891|1895|1908)/' && return 0
  return 1
}
[ $# -gt 0 ] || set -- er3 vo3 fl3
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
    [ $n -le ${CHAIN_WAIT_MIN:-240} ] || { echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): the box stayed held or silent for ${CHAIN_WAIT_MIN:-240} min before $job: nothing sent"; exit 75; }
    [ $((n % 5)) -ne 1 ] || echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): waiting before $job (code $c: 0 a job of task 1891, 1895 or 1908 is there, 3 task 1908's first answers are not out, 2 no answer)"
    sleep 60
  done
  echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): sending $job ($what)"
  BROKER_BOX_QUIET=1 "$H/templates/broker-box/send.sh" run $BOX 1906 "$job" 570 "$what" -- bash $R "$job" $args
  rc=$?
  echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): $job ended with code $rc"
  case $rc in 0 | 7) "$H/bin/ttp" progress report result --key "t1906-$job" "$job ($what) ended with code $rc on $BOX" ;; *) "$H/bin/ttp" progress report failure --key "t1906-$job" "$job ended with code $rc on $BOX" ;; esac
  case $rc in 0 | 7) ;; *) echo "chain1906: $job ended $rc (not 0, not 7 = stopped on time): the chain stops here"; exit $rc ;; esac
done
echo "chain1906 $(TZ=America/Los_Angeles date +%H:%M): all jobs ended 0"
