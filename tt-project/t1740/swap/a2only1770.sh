#!/bin/bash
# a2only1770.sh: task 1770's arm a2 alone (QKV, FF_UP and attention multiplies at HiFi4) on yyz2-d30u08, for a new
# start after chain1770.sh ended with 75 (the lane stayed busy). Same job and read as chain1770.sh's last two steps.
# Exit: go1740.sh's rc (75 = the lane stayed busy again), 0 once the rows are read.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; S=$P/t1740/swap; D=/home/smarton/fasth3/data/t1740/swap
export T1740_BOXES=yyz2-d30u08 T1740_PLAN=lex4s-n243-f4-a-s44,lex4s-n243-f4-a-s42 T1740_TASK=1770 T1740_RESENDS=2
say() { echo "a2only1770 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
T1740_LABEL=t1770lx-served-mm4all T1740_WHAT="port arms, LightX2V v1.3 10 s as served, seeds 44 and 42: attention, QKV and FF_UP multiplies at HiFi4" bash $S/go1740.sh port-mm4all; rc=$?
say "t1770lx-served-mm4all (port-mm4all) rc $rc"; [ $rc = 0 ] || exit $rc
bash $S/read1770.sh t1770lx-served-mm4all > $D/read/port-read-mm4all.log 2>&1
say "arm a2 read: $(grep -a '^MAX' $D/read/port-t1770lx-served-mm4all.txt | tr '\n' ' ')"
