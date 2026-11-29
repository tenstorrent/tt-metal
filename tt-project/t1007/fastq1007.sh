#!/bin/bash
# fastq1007.sh <label>...: the CPU steps of the 15 s cells on Mystic fused at 0.25, verdict steps first. It replaces
# postq1007.sh, whose list scored a label's motion smoothness (27 min a 15 s clip) before the next label's rows.
# Lane A, per label in order once chain1007q.<label>.end is there: the table, the background measure, the audio
# measure and the three fast VBench dimensions -> post/<label>.fast.done (failed steps; 8 or 9: no clips).
# Lane B, behind lane A: motion smoothness of each label's seed 0 pair, then of its seed 1 pair -> post/<label>.done.
# Each lane holds at most one scoring place. It takes over from the two older post jobs without stopping a scoring
# process: post1007 (run 3585) is stopped once p8.done is there and postq1007 (run 3603) once qr4p.done is there
# (each then sleeps before its next step); the sheet's rows.json loop starts when postq1007 is gone.
# Safe to rerun. Ends when every label is done or the chain ended without the rest, or after 20 h.
# Launch: ttp detach fastq1007 --idle-ok "waits on the cells' device jobs, then on scoring places" -- bash tt-project/t1007/fastq1007.sh qr4p qr4l qr8p qr8l qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t1007; H=$G/tt-project/harness/bin
R=/home/smarton/fasth3/data/t1007; P=$R/post
S=/home/smarton/fasth3/private/sol-mystic-15s-sheet; PY=$G/python_env/bin/python
FAST=subject_consistency,background_consistency,imaging_quality
say() { echo "[fastq1007] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
mkdir -p $P/vb $P/audio $S; [ -n "${FASTQ_ONLY_A:-}" ] || rm -f $P/fastq.stop $P/fastq.a.over
END=$(($(date +%s) + 20 * 3600))
[ -n "${FASTQ_ONLY_A:-}" ] || trap ': > $P/fastq.stop' EXIT
late() { { [ -z "${FASTQ_ONLY_A:-}" ] && [ -e $P/fastq.stop ]; } || [ "$(date +%s)" -ge $END ]; }
over() { [ -e $T/chain1007q.done ] || grep -qE 'gave up|prep failed' <(tail -1 $T/goq1007.status 2> /dev/null); }
cellof() { sed -n 's/^[a-z,]*=\([^/;]*\).*/\1/p' $T/$1.plan | head -1; }
vbtxt() { grep -h '^VB ' $P/vb/$1.*.log > $P/$1.vb.txt.tmp 2> /dev/null; mv -f $P/$1.vb.txt.tmp $P/$1.vb.txt; }

takeover() { # <mark the old job writes> <the old job's rc file> <why>
  until [ -e $1 ] || [ -e $2 ]; do late && return; sleep 10; done
  [ -e $2 ] || $H/ttp detach --stop $2 --why "$3" > /dev/null 2>&1 || say "could not stop $(basename $2 .rc)"
}

lane_a() {
  for label in "$@"; do
    [ ! -e $P/$label.fast.done ] || continue
    cell=$(cellof $label)
    until [ -s $T/chain1007q.$label.end ]; do
      if over; then sleep 5; [ -s $T/chain1007q.$label.end ] || { say "$label: the chain ended without its job"; echo 8 > $P/$label.fast.done; continue 2; }; fi
      late && return
      sleep 60
    done
    C=$R/out025-$(cut -c1-12 $T/goq.commit)/$cell
    if [ -z "$cell" ] || ! ls $C/dense_s*.mp4 > /dev/null 2>&1 || ! ls $C/sol_s*.mp4 > /dev/null 2>&1; then
      say "$label ($cell): no pair of clips in $C"; echo 9 > $P/$label.fast.done; continue
    fi
    [ -z "$(find $C -name '*.mp4' -newermt '-60 seconds')" ] || sleep 50 # a clip is taken once it is at rest
    rc=0; echo "blx04 $C" > $P/$label.where
    $PY $T/fasth3_ab.py table $C/results.jsonl > $P/$label.table.txt 2>&1 || { rc=$((rc + 1)); say "$label: table failed"; }
    L=$P/$label.fast.list; : > $L
    for f in $C/dense_s*.mp4 $C/sol_s*.mp4; do
      t=$(basename $f .mp4); echo "$f $cell.$t $FAST $P/vb/$label.$t.fast.log" >> $L
    done
    $H/fasth3-score --list $L > $P/$label.fast.log 2>&1 &
    score=$!
    if [ "$(grep -c . $P/$label.bg.jsonl 2> /dev/null)" != "$(ls $C/dense_s*.mp4 | wc -l)" ]; then
      mkdir -p $S/bg/$cell
      $H/fasth3-cpu $PY $G/tt-project/t990/bgstab.py $C $C --dense-glob 'dense_s*.mp4' --arm-glob 'sol_s*.mp4' --cell $cell \
        --out $P/$label.bg.jsonl --viz $S/bg/$cell > $P/$label.bg.log 2>&1 || { rc=$((rc + 1)); say "$label: bgstab failed: $(tail -1 $P/$label.bg.log)"; }
    fi
    $H/fasth3-cpu $PY -I $T/audioq1007.py $C $label $cell > $P/$label.audio.log 2>&1 || { rc=$((rc + 1)); say "$label: audio failed: $(tail -1 $P/$label.audio.log)"; }
    wait $score || { rc=$((rc + 1)); say "$label: fast scoring failed: $(tail -1 $P/$label.fast.log)"; }
    vbtxt $label
    echo $rc > $P/$label.fast.done
    say "$label ($cell): verdict steps done, $rc failed, $(grep -c . $P/$label.vb.txt) VB line(s), $(grep -c . $P/$label.bg.jsonl 2> /dev/null) background row(s)"
    $H/ttp progress report result --key t1007-fast-$label "verdict steps of $cell (0.25 file): $rc failed" > /dev/null 2>&1
  done
}

lane_b() {
  # postq1007 scores qr4p's motion smoothness until it writes qr4p.done: wait for it to be gone, so that
  # verdict rows get the free places first
  until [ -e $G/tt-project/state/runs/3603/postq1007.rc ]; do late && return; sleep 30; done
  while ! late; do
    pick=""; open=0
    for seed in 0 1; do
      for label in "$@"; do
        [ ! -e $P/$label.done ] || continue
        open=1
        fast=$(cat $P/$label.fast.done 2> /dev/null) || continue
        if [ "$fast" -ge 8 ]; then echo $fast > $P/$label.done; continue; fi
        [ ! -e $P/$label.ms$seed.done ] || continue
        pick=$label; break 2
      done
    done
    if [ -z "$pick" ]; then
      [ $open = 1 ] && [ ! -e $P/fastq.a.over ] || return 0
      sleep 60; continue
    fi
    label=$pick; cell=$(cellof $label); C=$R/out025-$(cut -c1-12 $T/goq.commit)/$cell
    L=$P/$label.ms$seed.list; : > $L
    for t in dense_s$seed sol_s$seed; do
      echo "$C/$t.mp4 $cell.$t.ms motion_smoothness $P/vb/$label.$t.ms.log" >> $L
    done
    $H/fasth3-score --list $L > $P/$label.ms$seed.log 2>&1
    echo $? > $P/$label.ms$seed.done
    vbtxt $label
    [ ! -e $P/$label.ms0.done ] || [ ! -e $P/$label.ms1.done ] || echo $(($(cat $P/$label.ms0.done) + $(cat $P/$label.ms1.done))) > $P/$label.done
    say "$label: motion smoothness of the seed $seed pair ended $(cat $P/$label.ms$seed.done)"
  done
}

# FASTQ_ONLY_A=1 (run 3660: the chain's second launch, for the labels whose jobs were cancelled in the queue): lane A
# only, beside an older instance that may still score motion smoothness; it neither reads nor writes the stop marks.
if [ -n "${FASTQ_ONLY_A:-}" ]; then
  lane_a "$@"; $PY $T/rowsq1007.py --note > $P/rowsq.log 2>&1; say "lane A over"; exit 0
fi
takeover $P/p8.done $G/tt-project/state/runs/3585/post1007.rc "t1007: the 0.75 cells are scored; its other labels never run (user msg 1613)" &
( takeover $P/qr4p.done $G/tt-project/state/runs/3603/postq1007.rc "t1007: fastq1007.sh took over (verdict steps before motion smoothness)"
  until late; do $PY $T/rowsq1007.py --note > $P/rowsq.log 2>&1; sleep 60; done ) &
lane_a "$@" &
A=$!
lane_b "$@" &
B=$!
wait $A; : > $P/fastq.a.over
wait $B
$PY $T/rowsq1007.py --note > $P/rowsq.log 2>&1
say "over"
