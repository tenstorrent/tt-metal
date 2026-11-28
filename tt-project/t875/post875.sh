#!/bin/bash
# post875.sh look | score-urgent | score-rest: t875's CPU work on the clips chain875.sh's jobs leave, each as its
# own detached loop that ends once the chain has ended (chain.done) and nothing is left for it.
#   look          per finished cell, in priority order: the sheet's images (sheet875.py frames), the audio raw and
#                 after sulphur's export (audio875.py), the timing table and its reconcile lines (fasth3_ab.py,
#                 fasth3-reconcile), index.html; then the marker look-<cell> (fail-look-<cell> with the reason).
#   score-urgent  10Eros-Max 10 s, 4 forwards (the cell the user wants on by default once it holds): the default
#                 and the first-2 arm on blx04's shared scoring places, one clip after another, in three passes
#                 (the three fast dimensions, motion smoothness, dynamic degree) so the fast ones are in early;
#                 then vbsum-eros243f4.txt and the marker ready-eros243f4.
#   score-rest    every other clip through fasth3-score's own route (exabox CPUs through Slurm beyond 4 clips; its
#                 jobs wait in the queue for a node): the urgent cell's first-3 arm and each other cell, one list
#                 per pass of all cells that are in; five dimensions; the marker ready-<cell> (ready-eros243f4k3
#                 for the first-3 arm; fail-score-<cell> when a clip of it has no score).
# Launch each: ttp detach post875-<mode> --step none --idle-ok "<what it waits on>" -- bash tt-project/t875/post875.sh <mode>
# Scoring only through harness/bin/fasth3-score; other CPU steps through harness/bin/fasth3-cpu.
set -o pipefail
MODE=${1:?look | score-urgent | score-rest}
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t875; R=/home/smarton/fasth3/data/t875
PY="$G/python_env/bin/python -I"; CPU=$G/tt-project/harness/bin/fasth3-cpu; SCORE=$G/tt-project/harness/bin/fasth3-score
ORDER="eros243f4 hyperflow243 base243 lightx2v158 lightx2v243 eros243f8"
mkdir -p $R/vb $R/tmp
arms() {
  case $1 in
    eros243f4) echo "f4_k0 f4_k2s23 f4_k3s23";; eros243f8 | hyperflow243) echo "f8_k0 f8_k2s23 f8_k4s23";;
    base243) echo "f49_k0 f49_k24s23";; *) echo "f4_k0 f4_k2s23";;
  esac
}
say() { echo "$(date -u '+%F %T') [$MODE] $*"; }
# a cell's clips are in: its jobs ended it, or the chain ended and left some clips of it
in_() { [ -e $R/out/$1/done ] || { [ -e $R/chain.done ] && ls $R/out/$1/f*_s0.mp4 > /dev/null 2>&1; }; }
gone() { [ -e $R/chain.done ] && ! ls $R/out/$1/f*_s0.mp4 > /dev/null 2>&1; }  # the chain ended without a clip of it

look() {
  local c=$1 a base arm q line rc
  read -r -a a <<< "$(arms $c)"; base=${a[0]}
  $CPU $PY $D/sheet875.py frames $c || return 1
  $CPU $PY $D/audio875.py $c > /dev/null || return 1
  $PY $D/fasth3_ab.py table $R/out/$c/results.jsonl > $R/table-$c.txt.new || return 1
  mv $R/table-$c.txt.new $R/table-$c.txt
  : > $R/reconcile-$c.txt.new
  for arm in "${a[@]:1}"; do
    q=$($PY $D/fasth3_ab.py table $R/out/$c/results.jsonl --reconcile $base $arm forwards,set-up) || { echo "$arm against $base: no steady clips of both" >> $R/reconcile-$c.txt.new; continue; }
    line=$(echo "$q" | $G/tt-project/harness/bin/fasth3-reconcile); rc=$?
    case $rc in
      0) echo "$arm against $base: forwards + set-up explain the whole-clip change within 0.1 s" >> $R/reconcile-$c.txt.new;;
      1) echo "$arm against $base: $line" >> $R/reconcile-$c.txt.new;;
      *) echo "$arm against $base: the check itself failed (rc $rc)" >> $R/reconcile-$c.txt.new;;
    esac
    echo "$q" >> $R/reconcile-$c.json.new
  done
  mv $R/reconcile-$c.txt.new $R/reconcile-$c.txt; [ ! -e $R/reconcile-$c.json.new ] || mv $R/reconcile-$c.json.new $R/reconcile-$c.json
  python3 $D/sheet875.py html
}

# list <file> <cell> <dims or -> <log suffix> <arm>...: the clips of these arms that exist
list() {
  local f=$1 c=$2 dims=$3 suf=$4 arm s; shift 4
  : > $f
  for arm in "$@"; do for s in 0 1 2 3 4; do
    [ -e $R/out/$c/${arm}_s$s.mp4 ] && echo "$R/out/$c/${arm}_s$s.mp4 t875_${c}_${arm}_s$s${suf/./_} $dims $R/vb/${c}_${arm}_s$s$suf.log" >> $f
  done; done
  [ -s $f ]
}
summary() { $PY $D/vbsum875.py $1 > /dev/null; python3 $D/sheet875.py html; }
# scored <cell> <log suffix> <arm>...: every clip of these arms that exists has its VB line
scored() {
  local c=$1 suf=$2 arm s; shift 2
  for arm in "$@"; do for s in 0 1 2 3 4; do
    [ -e $R/out/$c/${arm}_s$s.mp4 ] || continue
    grep -q '^VB ' $R/vb/${c}_${arm}_s$s$suf.log 2> /dev/null || return 1
  done; done
}
rest_arms() { if [ $1 = eros243f4k3 ]; then echo f4_k3s23; else arms $1; fi; }

while :; do
  did=0; left=0
  case $MODE in
    look)
      for c in $ORDER; do
        [ -e $R/look-$c ] || [ -e $R/fail-look-$c ] || gone $c && continue
        left=1; in_ $c || continue
        say "$c: look"
        if look $c > $R/post-look-$c.log 2>&1; then touch $R/look-$c; say "$c: look done"
        else tail -5 $R/post-look-$c.log > $R/fail-look-$c; say "$c: look FAILED, see $R/post-look-$c.log"; fi
        did=1; break
      done;;
    score-urgent)
      c=eros243f4
      if [ -e $R/ready-$c ] || [ -e $R/fail-score-$c ] || [ -e $R/fail-look-$c ] || gone $c; then :
      elif [ -e $R/look-$c ]; then
        bad=0
        for pass in fast:subject_consistency,background_consistency,imaging_quality motion:motion_smoothness dynamic:dynamic_degree; do
          list $R/vb-$c.${pass%%:*}.list $c ${pass#*:} .${pass%%:*} f4_k0 f4_k2s23 || { bad=1; break; }
          say "$c: pass ${pass%%:*}"
          $SCORE --local --list $R/vb-$c.${pass%%:*}.list >> $R/post-score-$c.log 2>&1 || bad=1
          summary $c >> $R/post-score-$c.log 2>&1
        done
        if [ $bad = 0 ]; then touch $R/ready-$c; say "$c: scores in"; else tail -5 $R/post-score-$c.log > $R/fail-score-$c; say "$c: scoring FAILED"; fi
        did=1
      else left=1; fi;;
    score-rest)
      # one list of every cell whose clips are in and looked at: one fasth3-score call, so one set of Slurm jobs
      : > $R/vb-rest.list; todo=""
      for c in eros243f4k3 hyperflow243 base243 lightx2v158 lightx2v243 eros243f8; do
        cell=${c%k3}
        [ -e $R/ready-$c ] || [ -e $R/fail-score-$c ] || [ -e $R/fail-look-$cell ] || gone $cell && continue
        left=1; [ -e $R/look-$cell ] || continue
        list $R/vb-$c.list $cell - "" $(rest_arms $c) && cat $R/vb-$c.list >> $R/vb-rest.list && todo="$todo $c"
      done
      if [ -n "$todo" ]; then
        say "scoring$todo ($(wc -l < $R/vb-rest.list) clips)"
        FASTH3_SCORE_EXABOX_WAIT=21600 $SCORE --list $R/vb-rest.list >> $R/post-score-rest.log 2>&1; say "fasth3-score rc $?"
        for c in $todo; do
          cell=${c%k3}; summary $cell >> $R/post-score-rest.log 2>&1
          if scored $cell "" $(rest_arms $c); then touch $R/ready-$c; say "$c: scores in"
          else tail -5 $R/post-score-rest.log > $R/fail-score-$c; say "$c: scoring FAILED"; fi
        done
        did=1
      fi;;
    *) echo "unknown mode $MODE"; exit 2;;
  esac
  [ $did = 1 ] && continue
  [ $left = 0 ] && [ -e $R/chain.done ] && break
  sleep 60
done
say "nothing left"
