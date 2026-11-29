#!/bin/bash
# t1007: model-free records while the text and start-frame rows render (chain1007q) and score (fastq1007.sh). Per label,
# once post/<label>.fast.done is there: its side-by-side sheets (sbs1007.sh), a `ttp note` with its numbers (no
# verdict: a look decides) and a progress result. Every 100 minutes the o93 and o225 records with the count so far.
# Ends when every label is scored, when the chain has ended and its rendered labels are scored, or at the time bound.
#   ttp detach watch1007 --idle-ok "waits on the blx04 chain and the scoring" -- bash watch1007.sh <end epoch> <label>...
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1007; R=/home/smarton/fasth3/data/t1007; T=$P/harness/bin/ttp
END=${1:?end epoch}; shift
last=$(date +%s); seen=" "
cellof() { sed -n 's/^[a-z,]*=\([^/;]*\).*/\1/p' $D/$1.plan | head -1; }
record() { # <evidence>
  local o
  for o in o93 o225; do $T obligation progress $o "$1" > /dev/null 2>&1 || $T obligation progress --task 1007 $o "$1" > /dev/null 2>&1 || true; done
  last=$(date +%s)
}
while :; do
  scored=0; rendered=0
  for l in "$@"; do
    [ ! -s $D/chain1007q.$l.end ] || rendered=$((rendered + 1))
    [ -e $R/post/$l.fast.done ] || continue
    scored=$((scored + 1))
    case "$seen" in *" $l "*) continue ;; esac
    seen="$seen$l "
    $P/harness/bin/fasth3-cpu bash $D/sbs1007.sh $l "$(cellof $l)" > $R/post/$l.sbs.log 2>&1 || true
    line=$(python3 -I $D/summ1007.py --line $l 2>&1 | head -1)
    $T note "t1007 rows, numbers only (the look and the verdict follow): $line" > /dev/null 2>&1 || true
    $T progress report result --key t1007-rows-$l "scored: $line" || true
  done
  state="$rendered of $# text and start-frame labels rendered, $scored scored (15 s, 0.25 fuse, dense against Sol, 3 seeds); reference 8 steps: commit f3310443cce7, landing $(cat $D/land1007b.sha 2> /dev/null || cat $D/land1007b.fail 2> /dev/null || echo 'waits on its default-path device run and the landscape VBench rows')"
  now=$(date +%s)
  [ $((now - last)) -lt 6000 ] || record "$state"
  if [ $scored = $# ] || [ $now -ge $END ] || { [ -e $D/chain1007q.done ] && [ $scored -ge $rendered ]; }; then
    record "$state"; echo "$state"; exit 0
  fi
  sleep 120
done
