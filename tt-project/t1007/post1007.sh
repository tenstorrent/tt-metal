#!/bin/bash
# post1007.sh <label>...: the CPU steps of a 15 s cell once its device job is over, on whichever box ran it. Safe to
# rerun. Per label it waits (at most 14 h) for chain1007b.<label>.end (blx04) or the label's line in xchain.results
# (exabox), then writes under /home/smarton/fasth3/data/t1007/post/:
#   <label>.table.txt  clip seconds per arm and stage (fasth3_ab.py table)
#   <label>.bg.jsonl   background rows, Sol against dense on the same seeds (t990 bgstab.py through fasth3-cpu; its
#                      pictures in the sheet folder's bg/<cell>/)
#   <label>.vb.txt     the VB lines (fasth3-score --list: the three fast dimensions for every clip, motion_smoothness
#                      for seeds 0 and 1 in rows of their own)
#   <label>.done       the count of failed steps (0 = all there; 9 = no pair of clips)
# Launch: ttp detach post1007 --idle-ok "waits on the cells' device jobs, then on scoring places" -- bash tt-project/t1007/post1007.sh p4 p8 r4 r8
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t1007; H=$G/tt-project/harness/bin
R=/home/smarton/fasth3/data/t1007; P=$R/post; X=/home/smarton/fasth3/data/exabox
S=/home/smarton/fasth3/private/sol-mystic-15s-sheet; PY=$G/python_env/bin/python
FAST=subject_consistency,background_consistency,imaging_quality
say() { echo "[post1007] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
mkdir -p $P/vb
for label in "$@"; do
  cell=$(sed -n 's/^[a-z,]*=\([^/;]*\).*/\1/p' $T/$label.plan | head -1)
  [ -n "$cell" ] || { say "$label: no cell in its plan"; exit 2; }
  END=$(($(date +%s) + 14 * 3600)); C=; box=
  until [ -n "$box" ]; do
    run=$(sed -n "s/^$label run=\([^ ]*\) .*/\1/p" $T/xchain.results 2> /dev/null | tail -1)
    if [ -s $T/chain1007b.$label.end ]; then box=blx04; C=$R/out-d80644b84b67/$cell
    elif [ -n "$run" ]; then box=exabox; C=$(dirname "$(find $X/$run -path "*/$cell/dense_s*.mp4" 2> /dev/null | head -1)")
    else [ "$(date +%s)" -lt $END ] || { say "$label: its job did not end in 14 h"; exit 3; }; sleep 60; fi
  done
  if ! ls $C/dense_s*.mp4 > /dev/null 2>&1 || ! ls $C/sol_s*.mp4 > /dev/null 2>&1; then
    say "$label ($cell, $box): no pair of clips in $C"; echo 9 > $P/$label.done; continue
  fi
  sleep 50 # a clip is taken once it is at rest
  rc=0; echo "$box $C" > $P/$label.where
  $PY $T/fasth3_ab.py table $C/results.jsonl > $P/$label.table.txt 2>&1 || { rc=$((rc + 1)); say "$label: table failed"; }
  mkdir -p $S/bg/$cell
  $H/fasth3-cpu $PY $G/tt-project/t990/bgstab.py $C $C --dense-glob 'dense_s*.mp4' --arm-glob 'sol_s*.mp4' --cell $cell \
    --out $P/$label.bg.jsonl --viz $S/bg/$cell > $P/$label.bg.log 2>&1 || { rc=$((rc + 1)); say "$label: bgstab failed: $(tail -1 $P/$label.bg.log)"; }
  L=$P/$label.vb.list; : > $L
  for f in $C/dense_s*.mp4 $C/sol_s*.mp4; do
    t=$(basename $f .mp4); echo "$f $cell.$t $FAST $P/vb/$label.$t.fast.log" >> $L
  done
  for f in $C/dense_s[01].mp4 $C/sol_s[01].mp4; do
    t=$(basename $f .mp4); echo "$f $cell.$t.ms motion_smoothness $P/vb/$label.$t.ms.log" >> $L
  done
  $H/fasth3-score --list $L > $P/$label.vb.log 2>&1 || { rc=$((rc + 1)); say "$label: scoring ended $?: $(tail -1 $P/$label.vb.log)"; }
  grep -h '^VB ' $P/vb/$label.*.log > $P/$label.vb.txt 2> /dev/null
  echo $rc > $P/$label.done
  say "$label ($cell, $box): done, $rc step(s) failed, $(grep -c . $P/$label.vb.txt) VB line(s), $(grep -c . $P/$label.bg.jsonl 2> /dev/null) background row(s)"
  $G/tt-project/harness/bin/ttp progress report result --key t1007-post-$label "post steps of $cell on $box: $rc failed" > /dev/null 2>&1
done
