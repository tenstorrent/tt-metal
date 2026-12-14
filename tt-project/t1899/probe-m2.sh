#!/bin/bash
# t1899 retry_when: exit 0 once arm M job m2 has ended on yyz2-d30u08 (done or stopped) or the chain has ended;
# 1 while it has not; 255 when ssh fails. Read-only.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7453
O=/mnt/raid/smarton/fasth3-d30u08/t1899/out/m2
if [ -s "$R/t1899-chain-m3.rc" ]; then echo "t1899: the arm M chain ended rc $(cat "$R/t1899-chain-m3.rc")"; exit 0; fi
timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "test -e $O/done -o -e $O/stopped"
r=$?
case $r in
  0) echo "t1899: arm M job m2 ended on yyz2-d30u08"; exit 0 ;;
  1) echo "t1899: waits on arm M job m2 (broker job 275 on yyz2-d30u08)"; exit 1 ;;
  *) echo "t1899: waits on arm M job m2 (broker job 275 on yyz2-d30u08)"; exit 255 ;;
esac
