#!/bin/bash
# t1899: once the main tree is staged on yyz2-d30u08, send arm M's jobs through the broker (send.sh):
# m1 (kernel compile and first clip), then m2/m3 while the job before stopped on time (rc 7).
# Runs detached. Gives up at DEADLINE (epoch). No device access of its own.
G=/home/smarton/fasth3/tt-metal
R=$G/tt-project/state/runs/7414
SEND=$G/tt-project/harness/templates/broker-box/send.sh
DEADLINE=${1:-1797273600}   # 10:40 PST 12-14
say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $*"; }
while [ ! -s "$R/t1899-stage-main.rc" ]; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { say "CHAIN gave up: main tree not staged by the deadline"; exit 3; }
  sleep 30
done
rc=$(cat "$R/t1899-stage-main.rc")
[ "$rc" = 0 ] || { say "CHAIN stop: stage-main ended rc $rc"; exit 4; }
for j in m1 m2 m3; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { say "CHAIN deadline before $j"; exit 0; }
  say "CHAIN sending $j"
  BROKER_BOX_QUIET=1 "$SEND" run yyz2-d30u08 1899 $j 570 "arm M $j: main ef845e9eb28a LightX2V as Console builds it" -- bash /mnt/raid/smarton/fasth3-d30u08/t1899/r1899.sh $j m plan-m1.json
  c=$?
  say "CHAIN $j rc $c"
  "$G/tt-project/harness/bin/ttp" progress report result --key "t1899-$j" "arm M job $j on yyz2-d30u08 ended rc $c" >/dev/null 2>&1 || true
  case $c in 0) break ;; 7) ;; *) exit 5 ;; esac
done
say "CHAIN end"
