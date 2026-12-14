#!/bin/bash
# vb1801.sh (task 1801, labels t1801t-served and t1801e-served): the VBench LISTS of the 30 timed clips (text and
# first+last, seeds 42-44, each as f6-dense, f6-t2, f4-dense, f4-s23, f4-s24), for line (1) of RULE-1801.txt.
# This file only writes list files and prints the command that starts the scorer; it starts no scoring itself.
#   bash vb1801.sh list [t|e]   writes $V/t1801-dev.list and $V/t1801-cpu.list (with t or e: one kind only, as
#                               $V/t1801-dev-<kind>.list and $V/t1801-cpu-<kind>.list) and prints the start command
#   bash vb1801.sh cpu          writes $V/t1801-cpu-need.list: the CPU list's lines of the clips that rows.txt names
#                               with `CPU-NEED <clip>` (a line within 0.002 of its bar: the arm's clip and the twin's
#                               three, the bar), and prints the start command of the CPU scoring
# A list line is `<clip.mp4> <tag> <dims> <log file>`; the clips are the driver's exports (as task 1781 scored them):
#   device  tags t1801-<clip>,  logs $V/logs-dev/t1801-<clip>.log
#   CPU     tags t1801c-<clip>, logs $V/logs/t1801c-<clip>.log
# The scorer's own spread of line (1): the twin f6-dense of text seed 42 is in the list twice, under a second tag
# (device t1801r-<clip>, CPU t1801cr-<clip>); rows1801.py takes the absolute difference of the two per dimension.
# The CPU list of `cpu` carries that clip's two lines as well whenever it has a line at all.
# The scorer skips a row whose log has a `VB ` line, so the same start command resumes. rows1801.py reads the logs;
# `bash post1801.sh rows` puts the scores into the rows.
# Log: $V/vb1801.log. Exit: 0 written, 1 a clip is not here (no list written) or no rows.txt, 2 a wrong call.
# No kill by name, no sudo, no scoring and no vbench python called from here.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project
D=/home/smarton/fasth3/data/flash-4step; V=$D/vb; LOG=$V/vb1801.log; RW=$D/rows
SCORE=$P/harness/bin/fasth3-score
DIMS=subject_consistency,background_consistency,imaging_quality,motion_smoothness
SEEDS=(42 43 44)
ARMS=(f6-:-d5 f6-:-d2 f4-:-d3 f4-:-d1 f4-:-d0)   # f6-dense (the twin), f6-t2, f4-dense, f4-s23, f4-s24
REP=st1s-n243-f6-t-s42-d5                         # scored twice: the scorer's spread
MODE=${1:-list}; KIND=${2:-all}
case $MODE in list|cpu) ;; *) sed -n '2,20p' "$0"; exit 2 ;; esac
case $KIND in all|t|e) ;; *) sed -n '2,20p' "$0"; exit 2 ;; esac
mkdir -p $V/logs-dev $V/logs || exit 2
now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say(){ echo "$(now) $*" | tee -a $LOG; }
lab(){ case $1 in st1s*) echo t1801t-served ;; ex4s*) echo t1801e-served ;; esac; }
clip(){ local l; l=$(lab $1); echo "$D/out/$l/$l-$1.mp4"; }
toks(){ # toks <t|e|all>: the timed clips in the job's order (no warm-up clip)
  local q sc m a s
  for q in t e; do
    [ $1 = all ] || [ $1 = $q ] || continue
    [ $q = t ] && { sc=st1; m=t; } || { sc=ex4; m=e; }
    for a in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do echo "${sc}s-n243-${a%%:*}$m-s$s${a##*:}"; done; done
  done
}

lists(){ # the two lists of a kind (or of both), whole or not at all: a clip that is not here is named
  local sfx= t f miss=0 n=0 dl cl
  [ $KIND = all ] || sfx=-$KIND
  dl=$V/t1801-dev$sfx.list; cl=$V/t1801-cpu$sfx.list
  : > $dl.tmp; : > $cl.tmp
  for t in $(toks $KIND); do
    f=$(clip $t)
    [ -s $f ] || { say "clip not here: $f"; miss=$((miss+1)); continue; }
    echo "$f t1801-$t $DIMS $V/logs-dev/t1801-$t.log" >> $dl.tmp
    echo "$f t1801c-$t $DIMS $V/logs/t1801c-$t.log" >> $cl.tmp
    n=$((n+1))
    if [ $t = $REP ]; then
      echo "$f t1801r-$t $DIMS $V/logs-dev/t1801r-$t.log" >> $dl.tmp
      echo "$f t1801cr-$t $DIMS $V/logs/t1801cr-$t.log" >> $cl.tmp
    fi
  done
  if [ $miss -ne 0 ]; then rm -f $dl.tmp $cl.tmp; say "$miss clips are not here: no list written"; return 1; fi
  mv $dl.tmp $dl && mv $cl.tmp $cl || return 1
  say "lists: $dl and $cl ($n clips, $(wc -l < $dl) lines each; the second line of $REP is the scorer's spread)"
  [ $KIND = e ] && say "note: the spread's clip $REP is a text clip: it is in the text list and the list of both kinds, not in this one"
  say "device scoring is started with (project host, not inside fasth3-cpu):"
  say "  ttp detach t1801-vb$sfx --idle-ok \"waits on the yyz2-c21u08 lock\" -- $SCORE --device --list $dl"
  say "then: bash $(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/post1801.sh rows"
}

need(){ # the CPU list's lines of the clips that rows.txt names with `CPU-NEED <clip>`, and the spread's two lines
  local t n=0 o=$V/t1801-cpu-need.list f
  [ -s $RW/rows.txt ] || { say "no $RW/rows.txt: run post1801.sh (or its rows mode) first"; return 1; }
  : > $o.tmp
  for t in $(grep -a '^CPU-NEED ' $RW/rows.txt | awk '{print $2}' | sort -u); do
    f=$(clip $t)
    [ -n "$(lab $t)" ] && [ -s $f ] || { say "CPU-NEED $t: no such clip here, left out"; continue; }
    echo "$f t1801c-$t $DIMS $V/logs/t1801c-$t.log" >> $o.tmp; n=$((n+1))
  done
  if [ $n -gt 0 ]; then
    f=$(clip $REP)
    if [ -s $f ]; then
      grep -aqF " t1801c-$REP " $o.tmp || echo "$f t1801c-$REP $DIMS $V/logs/t1801c-$REP.log" >> $o.tmp
      echo "$f t1801cr-$REP $DIMS $V/logs/t1801cr-$REP.log" >> $o.tmp
    else say "the spread's clip is not here: $f"; fi
  fi
  mv $o.tmp $o || return 1
  say "CPU list of the lines near their bar: $o ($n clips named by rows.txt, $(wc -l < $o) lines with the spread's two)"
  if [ $n -eq 0 ]; then say "rows.txt names no clip: nothing to score on CPU"; return 0; fi
  say "CPU scoring is started with (project host; about 9 min a clip):"
  say "  ttp detach t1801-vb-cpu --idle-ok \"waits on the scoring host\" -- $SCORE --list $o"
  say "then: bash $(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/post1801.sh rows"
}

if [ $MODE = list ]; then lists; exit $?; fi
need; exit $?
