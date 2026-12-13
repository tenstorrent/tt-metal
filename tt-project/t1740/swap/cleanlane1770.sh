#!/bin/bash
# Task 1770 (continues 1740): remove task 1740's own folder t1740 inside a FastH3 lane folder (never the lane folder
# itself) and close its ledger entry. Disk only, no device.
# usage: cleanlane1770.sh <alias yyz2-c21u08|yyz2-d30u08> <ledger id>   (run under `ttp lock <alias>`)
set -u
A=$1; ID=$2; T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
case "$A" in yyz2-c21u08|yyz2-d30u08) ;; *) echo "refuse: $A is not a lane of task 1740"; exit 2;; esac
SUB=t1740
D=/mnt/raid/smarton/fasth3-${A#yyz2-}/$SUB
timeout 300 ssh -o BatchMode=yes -o ConnectTimeout=12 "$A" "test -d $D || { echo ABSENT $D; exit 0; }; rm -rf $D; test ! -e $D && echo GONE $D" || { echo "ssh or rm failed on $A"; exit 1; }
$T machines change close "$ID" --why "task 1770: own folder $D removed on $A; its clips and rows are on the project host" && echo "CLOSED $ID"
