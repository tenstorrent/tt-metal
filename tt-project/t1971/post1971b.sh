#!/bin/bash
# Task 1971, follow-on poster (run 8115): post1971.sh with end rules that know list runs b, c, d. It waits until the first
# poster has ended (its .rc in <run dir>), so no line is posted twice, then goes on from the same record.
# Run: ttp detach t1971-post2 --idle-ok "waits on the scoring places and the blx04 broker" -- bash tt-project/t1971/post1971b.sh <run dir of the first poster> <run dir of list runs b, c, d>
# The first poster: model-free poster (coordinator's updates of 13:02 and 13:18 PST 12-16: 'post each CPU row as it comes', the
# loudness lines again on the head with the second-pass sound). Run detached:
#   ttp detach t1971-post --idle-ok "waits on the scoring places and the blx04 broker" -- bash tt-project/t1971/post1971.sh <run dir>
# <run dir> holds the .rc files of t1971-cpu-blx04 (list score/list-blx04-a.txt) and of chain t1971-c9 (jobs j18, j17, j19).
# Posts, once each, as a `ttp note`:
#   - the CPU motion_smoothness line of fl10p4, st6, fl15, tx5, st5 when its six clips are scored (cpurows1971.py's line with
#     its bar; 'STOP fl15' if fl15's line is under its bar);
#   - the sound line of each finished cell of j18, j17, j19 (sound1971.py's line; fl6s as 'ROWS fl6 loudness re-read').
# It writes no VERDICT line: that is a model run's, by the written lines.
# Every post goes to $D/posted-8065.txt as <key> TAB <ttp note's exit code> TAB <time> TAB <text>: a later run posts again
# what has a non-zero code. Ends when all is posted, when both jobs have ended and one more round has run, or after 4 h (this follow-on: every list run a-d and chain c9 ended, or 8 h after it took over).
set -u
R=${1:?run dir of the first poster, list run a and chain c9}
R2=${2:?run dir of list runs b, c, d}
D=/home/smarton/fasth3/data/t1971
ROOT=/home/smarton/fasth3/tt-metal
cd $ROOT || exit 1
P=$D/posted-8065.txt
touch $P
declare -A CELLS=([j18]="fl10p4s" [j17]="st6s fl15s fl10s fl6s st10s tx10s st5s tx5s" [j19]="fl5p4s st5p4s st10p4s tx10p4s")
post() { # <key> <text>
  local rc
  tt-project/harness/bin/ttp note "$2" > /dev/null 2>&1
  rc=$?
  printf '%s\t%s\t%s\t%s\n' "$1" "$rc" "$(TZ=America/Los_Angeles date '+%H:%M PST')" "$2" >> $P
}
seen() { grep -q "^$1	" $P; }
while [ ! -s $R/t1971-post.rc ]; do sleep 30; done
SECONDS=0
last=0
while :; do
  open=0
  rows=$(python_env/bin/python tt-project/t1971/cpurows1971.py 2> /dev/null)
  for c in fl10p4 st6 fl15 tx5 st5; do
    seen cpu-$c && continue
    l=$(printf '%s\n' "$rows" | grep "^$c motion_smoothness seeds" | head -1)
    [ -n "$l" ] || { open=1; continue; }
    w="scored on the project host's four scoring places"
    [ $c = st5 ] && w="off seeds 42 and 43 scored on the Beanfield host yyz2-c31u02 before the 13:02 PST update, the other four clips on the project host's four scoring places"
    n=$((4 + $(grep -c "^cpu-" $P)))
    case "$c:$l" in
      fl15:*MISS*) post cpu-$c "STOP fl15: its CPU motion_smoothness line is under its bar. $l ($w)" ;;
      *) post cpu-$c "ROWS lcm cells CPU rescore, $n: $l ($w)" ;;
    esac
  done
  for j in j18 j17 j19; do
    O=$D/out/$j
    need=0
    for c in ${CELLS[$j]}; do
      seen snd-$c && continue
      [ -e $O/done-$c ] && need=1 || open=1
    done
    [ $need = 1 ] || continue
    out=$(tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1971/sound1971.py $j 2> /dev/null)
    for c in ${CELLS[$j]}; do
      seen snd-$c && continue
      [ -e $O/done-$c ] || continue
      l=$(printf '%s\n' "$out" | grep "^ROWS $c: " | head -1)
      [ -n "$l" ] || { open=1; continue; }
      if [ $c = fl6s ]; then
        post snd-$c "ROWS fl6 loudness re-read: ${l#ROWS fl6s: } (job $j on tree 8f14ca6224ce, which holds 3f5bd8629a95; off and on from the same noise, off sends the switch as 0; the VERDICT line follows from a model run)"
      else
        post snd-$c "ROWS lcm cells sound on 8f14ca6224ce: ${l#ROWS } (job $j; off and on from the same noise, off sends the switch as 0)"
      fi
    done
  done
  [ $open = 0 ] && break
  [ $SECONDS -gt 28800 ] && break
  if [ -s $R/t1971-cpu-blx04.rc ] && [ -s $R2/t1971-cpu-blx04-b.rc ] && [ -s $R2/t1971-cpu-blx04-c.rc ] && [ -s $R2/t1971-cpu-blx04-d.rc ] && [ -s $R/t1971-c9.rc ]; then
    [ $last = 1 ] && break
    last=1
  fi
  sleep 60
done
echo "post1971: ended, $(wc -l < $P) line(s) in $P, open $open"
