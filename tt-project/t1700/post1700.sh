#!/bin/bash
# Project host side, after a stage of chain1700.sh (from task 1686's post1686.sh): the records and the seconds tables
# (sec1700.py), the same records as fasth3_ab.py's table, and the reconcile input of each pair. It judges nothing.
#   BOX1700=<lane> post1700.sh <clip stage j1|j2|j3|e1|e2>
#       the line in chain/<lane>/LABELS-<stage> (first name = the base: stage j1's or e1's stock, e2's own stock)
#       ->  $D/post/SEC-<stage>.txt, ab-<stage>.jsonl, AB-<stage>.txt, RECON-<stage>-<BASE>-<ARM>.{json,txt}
#       j2, j3 (their base is another job's stock, so the table says MIXED jobs): also SEC-<stage>-own.txt, the
#       stage's own labels alone (one job; the first of them is the base, e.g. lr23 for lr23-lofi-56)
#   BOX1700=<lane> post1700.sh s1 [<label, default fl1700s-blocks>]
#       the blocks label of chain/<lane>/BLOCKS-<label>: arms A to F are the label's blocks that have a clip (clip names <label>-a1-..)
#       ->  $D/post/SEC-<label>.txt, ab-<label>.jsonl, AB-<label>.txt, RECON-<label>-A-<B..F>.{json,txt}
# POST1700_NOFETCH=1: the records are read as they are on this host, nothing is fetched (no ssh; the dry test).
set -uo pipefail
st=${1:?stage}; H=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
D=${T1700_ROOT:-/home/smarton/fasth3/data/t1700}; C=$D/chain/${BOX1700:?the lane}; mkdir -p $D/post
AB=$P/harness/bin/fasth3_ab.py
psay() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
fetch() { [ -n "${POST1700_NOFETCH:-}" ] || bash $H/fetch1700.sh records "$@" < /dev/null; }
table() {  # table <name of the output files> <ARM=label[/prefix]>...: the first arm is the base
  local n=$1 base a r; shift
  python3 -I $H/sec1700.py $D/out "$@" --ab $D/post/ab-$n.jsonl > $D/post/SEC-$n.txt 2>&1 < /dev/null; psay "sec $n rc=$?"
  [ -e $AB ] || return 0
  python3 -I $AB table $D/post/ab-$n.jsonl > $D/post/AB-$n.txt 2>&1 < /dev/null
  base=${1%%=*}; shift
  for a in "$@"; do
    r=$D/post/RECON-$n-$base-${a%%=*}
    python3 -I $AB table $D/post/ab-$n.jsonl --reconcile $base ${a%%=*} "forwards,set-up" > $r.json 2> $r.err < /dev/null
    $P/harness/bin/fasth3-reconcile < $r.json > $r.txt 2>&1; psay "reconcile $n $base:${a%%=*} rc=$?"
  done
}
if [ $st = s1 ]; then
  l=${2:-fl1700s-blocks}
  [ -s $C/BLOCKS-$l ] || { echo "no $C/BLOCKS-$l: the blocks job of $l is not done"; exit 2; }
  fetch $l
  if [ -s $D/out/$l/results.jsonl ]; then
    args="A=$l/$l-a"   # block A is the base; of B to F the letters that have a clip record (A C E F and A B C D both work)
    for x in b c d e f; do grep -qE "\"$l-$x[0-9]+-" $D/out/$l/results.jsonl && args="$args ${x^^}=$l/$l-$x"; done
    table $l $args
  else
    echo "the blocks label $l has no record on this host: no seconds table" > $D/post/SEC-$l.txt; psay "sec $l: no record"
  fi
  psay "POST_END $st $l"; exit 0
fi
[ -s $C/LABELS-$st ] || { echo "no $C/LABELS-$st: the stage is not done"; exit 2; }
read -r cs line < $C/LABELS-$st
fetch $(echo "$line" | tr ' ' '\n' | sed 's/^[A-Z0-9]*=//')
have=; gone=
for x in $line; do if [ -s $D/out/${x#*=}/results.jsonl ]; then have="$have $x"; else gone="$gone $x"; fi; done
[ -z "$gone" ] || psay "no record on this host, left out of the table:$gone"
set -- $have
if [ $# -ge 1 ] && [ "$1" = "${line%% *}" ]; then
  table $st "$@"
  [ -z "$gone" ] || echo "NOT IN THIS TABLE (no record: the arm failed or did not run):$gone" >> $D/post/SEC-$st.txt
else
  echo "the base arm ${line%% *} has no record on this host: no seconds table" > $D/post/SEC-$st.txt; psay "sec $st: no base record"
fi
case $st in
j2|j3)  # the stage's own labels, one job: the second against the first
  own=; for x in ${line#* }; do [ -s $D/out/${x#*=}/results.jsonl ] && own="$own $x"; done
  set -- $own
  if [ $# -ge 2 ]; then table $st-own "$@"; else psay "sec $st-own: fewer than two of the stage's own labels have records"; fi ;;
esac
psay "POST_END $st"
