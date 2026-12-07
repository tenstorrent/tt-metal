#!/bin/bash
# seq1444.sh <head sha>: task 1444's first device jobs on blx04, one chain after another (one job of ours in line at
# a time; each job loads one model once). Arm S (the speed defaults 8-step HyperFlow is served with), then, only if
# S's chain ended clean: arm O (each speed default off; the same requests and noise as task 1445's clip A), and the
# two swaps in one process (Flash to 8-step HyperFlow, and back). Rules: /home/smarton/fasth3/private/flash/RULE-port.txt.
# Start: ttp detach flashseq1 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1444/seq1444.sh <sha>
set -u
export T1444_SHA=${1:?the head the jobs run}
D=/home/smarton/fasth3/tt-metal/tt-project/t1444
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44
OPT=wmos-n243-f6-t-s44,mos-n243-f6-t-s44,wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44
clean() { grep -q 'chain done fail=0' $D/$1.results 2>/dev/null; }
bash $D/chain1444.sh flashs1 flashs1 $PLAN $OPT 2
clean flashs1 || { echo "seq1444: arm S's chain did not end clean: nothing else submitted"; exit 0; }
bash $D/chain1444.sh flasho1 flasho1 $PLAN $OPT 2
bash $D/chain1444.sh flashw1 flashw1 mos-n107-f6-t-s44,swaph,hex4s-n243-f8-e-s44 - 2
bash $D/chain1444.sh flashw2 flashw2 hmos-n107-f8-t-s44,swapf,ex4s-n243-f6-e-s44 - 2
echo "seq1444: done"
