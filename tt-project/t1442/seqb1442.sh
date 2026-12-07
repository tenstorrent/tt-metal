#!/bin/bash
# seqb1442.sh: the two one-switch jobs of the 12:52 PST 12-07 order, one after the other (one job of ours in line).
D=/home/smarton/fasth3/tt-metal/tt-project/t1442; PLAN=ex4fl-10-f4-eu-s44-w,ex4fl-10-f4-eu-s44,ex4fl-10-f4-eu-s42
export RUN1442=run1442b.sh
rc1=0; bash $D/chain1442.sh cB1 Ls+Lf $PLAN - 2 || rc1=$?
[ $rc1 = 99 ] && exit 99
rc2=0; bash $D/chain1442.sh cB2 La+Lv $PLAN - 2 || rc2=$?
[ $rc1 = 0 ] || exit $rc1
exit $rc2
