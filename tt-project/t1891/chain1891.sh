#!/bin/bash
# t1891 chain: one arm per broker job (the whole 570 s for its tries), stopped at the first job that does not end 0,
# so a hang costs one broker reset. Run under `ttp detach`; each job goes through the broker-box kit.
set -u
K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box/send.sh
L=/mnt/raid/smarton/fasth3-d30u08
B=$L/build-a29b7b89691c
one() { # tag tree sha arm tries
  "$K" run yyz2-d30u08 1891 "$1" 570 "t1891 $1: $3 reference voice encode loop, split $4, $5 tries" -- \
    bash $L/t1891/bin/job1891.sh "$2" "$3" $B "$4" "$5"
  rc=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cat $L/t1891/rc/$1" 2>/dev/null)
  echo "CHAIN $1 rc: ${rc:-unread}"
  case "$rc" in "0 "*) return 0 ;; *) return 1 ;; esac
}
one a3 $L/t1847/tree-33060df8d39f 33060df8d39f off 60 || { echo "CHAIN stopped at a3"; exit 0; }
one a4 $L/t1847/tree-33060df8d39f 33060df8d39f on 200 || { echo "CHAIN stopped at a4"; exit 0; }
one a5 $L/t1891/tree-cfce12888e58 cfce12888e58 off 60 || { echo "CHAIN stopped at a5"; exit 0; }
one a6 $L/t1891/tree-cfce12888e58 cfce12888e58 on 200 || { echo "CHAIN stopped at a6"; exit 0; }
echo "CHAIN done"
