#!/bin/bash
KEY=${T1738_KEY:-pair}  # the chain key: names the tasks file, the label and the records folder
# vb1738.sh: the VBench list of task 1738's pair (base b and head n, seeds 44 42 43), for
#   ttp detach --idle-ok "waits on the scoring host" vb1738 -- tt-project/harness/bin/fasth3-score --list <data>/vb.list
# Imaging quality on rows of its own (the fast ones), motion smoothness after them. Scores nothing itself.
set -u
D=/home/smarton/fasth3/data/flash-floor-79872; F=$D/out/$KEY
mkdir -p $D/vb; : > $D/vb.list.tmp
for dim in imaging_quality motion_smoothness; do for s in 44 42 43; do for x in b n; do
  c=$F/t1738-$KEY-${x}ex4s-n243-f6-e-s$s.mp4
  [ -s $c ] && echo "$c t1738-$x-s$s-${dim%%_*} $dim $D/vb/t1738-$x-s$s-${dim%%_*}.log" >> $D/vb.list.tmp
done; done; done
mv $D/vb.list.tmp $D/vb.list; echo "$D/vb.list $(wc -l < $D/vb.list) rows"
