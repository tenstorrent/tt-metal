#!/bin/bash
# t1899: arm mf = arm M (main ef845e9eb28a as Console builds it) with MINIMAX_H3_DYNAMIC_LENGTH=0, the one
# switch Console leaves at its default: it splits the forwards' difference between that switch and the rest.
# Sends mf1 through the broker (send.sh), then mf2 if mf1 stopped on time (rc 7). Runs detached.
# Gives up at DEADLINE (epoch). No device access of its own.
G=/home/smarton/fasth3/tt-metal
SEND=$G/tt-project/harness/templates/broker-box/send.sh
DEADLINE=${1:-1797276120}   # 11:22 PST 12-14
say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $*"; }
for j in mf1 mf2; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { say "CHAIN deadline before $j"; exit 0; }
  say "CHAIN sending $j"
  BROKER_BOX_QUIET=1 "$SEND" run yyz2-d30u08 1899 $j 570 "arm mf $j: main ef845e9eb28a LightX2V, fixed length" -- bash /mnt/raid/smarton/fasth3-d30u08/t1899/r1899.sh $j mf plan-m1.json
  c=$?
  say "CHAIN $j rc $c"
  case $c in 0) break ;; 7) ;; *) exit 5 ;; esac
done
say "CHAIN end"
