#!/bin/bash
# Project host side, after a clip stage of chain1669.sh (a copy of task 1634's post1634c.sh): the records, the seconds
# table of the stage's line in chain/<lane>/LABELS-<stage> (first name = base), the reconcile input of each pair, and
# for the stages c1 and t the twin file. It judges nothing.
#   BOX1669=<lane> post1669.sh <stage>  ->  $D/post/SEC-<stage>.txt, AB-<stage>.txt, RECON-<stage>-<BASE>-<ARM>.{json,txt}
#                                           c1: TWIN-c1.txt, t: TWIN-t.txt, both joined in TWIN.txt
set -uo pipefail
st=${1:?stage}; H=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
D=${T1669_ROOT:-/home/smarton/fasth3/data/t1669}; C=$D/chain/${BOX1669:?the lane}; mkdir -p $D/post
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
AB=$P/harness/bin/fasth3_ab.py
N34=/home/smarton/fasth3/data/t1634/out
psay() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
[ -s $C/LABELS-$st ] || { echo "no $C/LABELS-$st: the stage is not done"; exit 2; }
read -r cs line < $C/LABELS-$st
bash $H/fetch1669.sh records $(echo "$line" | tr ' ' '\n' | sed 's/^[A-Z0-9]*=//') < /dev/null
have=; gone=
for x in $line; do if [ -s $D/out/${x#*=}/results.jsonl ]; then have="$have $x"; else gone="$gone $x"; fi; done
[ -z "$gone" ] || psay "no record on this host, left out of the table:$gone"
set -- $have
if [ $# -ge 1 ] && [ "$1" = "${line%% *}" ]; then
  python3 -I $H/sec1669.py $D/out $have --ab $D/post/ab-$st.jsonl > $D/post/SEC-$st.txt 2>&1 < /dev/null; psay "sec $st rc=$?"
  [ -z "$gone" ] || echo "NOT IN THIS TABLE (no record: the arm failed or did not run):$gone" >> $D/post/SEC-$st.txt
  if [ -e $AB ]; then
    python3 -I $AB table $D/post/ab-$st.jsonl > $D/post/AB-$st.txt 2>&1 < /dev/null
    base=${1%%=*}; shift
    for a in "$@"; do
      r=$D/post/RECON-$st-$base-${a%%=*}
      python3 -I $AB table $D/post/ab-$st.jsonl --reconcile $base ${a%%=*} "forwards,set-up" > $r.json 2> $r.err < /dev/null
      $P/harness/bin/fasth3-reconcile < $r.json > $r.txt 2>&1; psay "reconcile $st $base:${a%%=*} rc=$?"
    done
  fi
else
  echo "the base arm ${line%% *} has no record on this host: no seconds table" > $D/post/SEC-$st.txt; psay "sec $st: no base record"
fi
k=$cs-s44
case $st in
c1) "$CPU" $PY -I $H/twin1669.py "stage c1 on $BOX1669: this task's base, seed 44, against task 1634's clips of the same request" \
      $D/out/fl1669c-base fl1669c-base-$k $N34/fl1634eh2-bal fl1634eh2-bal-$k $N34/fl1634eh1-base fl1634eh1-base-$k > $D/post/TWIN-c1.txt 2>&1 < /dev/null
    psay "twin c1 rc=$?" ;;
t) "$CPU" $PY -I $H/twin1669.py "stage t on $BOX1669: the twin lane's base, seed 44, against stage c1's base" \
      $D/out/fl1669t-base fl1669t-base-$k $D/out/fl1669c-base fl1669c-base-$k > $D/post/TWIN-t.txt 2>&1 < /dev/null
    psay "twin t rc=$?" ;;
esac
case $st in c1|t) cat $D/post/TWIN-c1.txt $D/post/TWIN-t.txt > $D/post/TWIN.txt 2> /dev/null ;; esac
psay "POST_END $st"
