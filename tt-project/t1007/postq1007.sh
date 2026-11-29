#!/bin/bash
# postq1007.sh <label>...: the CPU steps of the 15 s cells on Mystic fused at 0.25 (post1007.sh for the q labels of
# chain1007q). Safe to rerun: a label with <label>.done is skipped. Per label it waits for chain1007q.<label>.end,
# then writes under /home/smarton/fasth3/data/t1007/post/ what post1007.sh writes (<label>.table.txt, .bg.jsonl,
# .vb.txt, .done). Beside that, every minute, rowsq1007.py --note copies new clips into the sheet folder, rewrites
# its rows.json and notes each orientation whose Sol clips are complete, whatever the scoring is busy with.
# Ends when every label is done, when the chain ended without a label's job, or after 20 h.
# Launch: ttp detach postq1007 --idle-ok "waits on the cells' device jobs, then on scoring places" -- bash tt-project/t1007/postq1007.sh qr4p qr4l qr8p qr8l qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t1007; H=$G/tt-project/harness/bin
R=/home/smarton/fasth3/data/t1007; P=$R/post
S=/home/smarton/fasth3/private/sol-mystic-15s-sheet; PY=$G/python_env/bin/python
FAST=subject_consistency,background_consistency,imaging_quality
say() { echo "[postq1007] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
mkdir -p $P/vb $S; rm -f $P/postq.stop
END=$(($(date +%s) + 20 * 3600))
( until [ -e $P/postq.stop ] || [ "$(date +%s)" -ge $END ]; do $PY $T/rowsq1007.py --note > $P/rowsq.log 2>&1; sleep 60; done ) &
trap ': > $P/postq.stop' EXIT
over() { [ -e $T/chain1007q.done ] || grep -qE 'gave up|prep failed' <(tail -1 $T/goq1007.status 2> /dev/null); }
for label in "$@"; do
  [ ! -e $P/$label.done ] || continue
  cell=$(sed -n 's/^[a-z,]*=\([^/;]*\).*/\1/p' $T/$label.plan | head -1)
  [ -n "$cell" ] || { say "$label: no cell in its plan"; exit 2; }
  until [ -s $T/chain1007q.$label.end ]; do
    if over; then sleep 5; [ -s $T/chain1007q.$label.end ] || { say "$label: the chain ended without its job"; continue 2; }; fi
    [ "$(date +%s)" -lt $END ] || { say "$label: its job did not end in 20 h"; exit 3; }
    sleep 60
  done
  C=$R/out025-$(cut -c1-12 $T/goq.commit)/$cell
  if ! ls $C/dense_s*.mp4 > /dev/null 2>&1 || ! ls $C/sol_s*.mp4 > /dev/null 2>&1; then
    say "$label ($cell): no pair of clips in $C"; echo 9 > $P/$label.done; continue
  fi
  sleep 50 # a clip is taken once it is at rest
  rc=0; echo "blx04 $C" > $P/$label.where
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
  say "$label ($cell): done, $rc step(s) failed, $(grep -c . $P/$label.vb.txt) VB line(s), $(grep -c . $P/$label.bg.jsonl 2> /dev/null) background row(s)"
  $H/ttp progress report result --key t1007-post-$label "post steps of $cell (0.25 file): $rc failed" > /dev/null 2>&1
done
$PY $T/rowsq1007.py --note > $P/rowsq.log 2>&1
say "over"
