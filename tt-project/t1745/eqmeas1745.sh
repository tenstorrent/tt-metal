#!/bin/bash
# eqmeas1745.sh: the flicker and pulse figures of the Console columns' equal-encode rows (message id 5185), after eqenc1745.sh.
# Per job in eq/jobs.tsv: kind a: first.py (line A, the rule's own script) on the equal-encode clip (line A, static text and leaves); kind e: first.py (eq), and
# method.py + pulse1432.py read on the equal-encode clip (eq) and on the clip as delivered (dl); kind t / emt:
# flicker1634c.py and pulse1634c.py on both (eq, dl). The scripts are the ones fd1745.sh uses, unchanged. CPU only, one call at
# a time through fasth3-cpu, python -I. Writes eq/m/<name>-<eq|dl>-*. No device.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/console-lines; EQ=$D/eq; O=$EQ/m; mkdir -p $O
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png
run() { local out=$1; shift; [ -s "$out" ] && return 0
  if "$@"; then mv "$out.tmp" "$out"; else echo "eqmeas1745: FAILED $out"; rm -f "$out.tmp"; fi; }
while IFS=$'\t' read -r name src kind seed; do
  case $name in fl1736-*) [ "${SET:-all}" = rest ] && continue;; *) [ "${SET:-all}" = flash ] && continue;; esac
  [ -n "${NAME:-}" ] && [ "$name" != "$NAME" ] && continue
  [ -s $EQ/$name.mp4 ] || continue
  for v in eq dl; do
    c=$EQ/$name.mp4; [ $v = dl ] && c=$src
    case $kind in
      a) [ $v = eq ] && { [ -s $O/$name-eq-first.txt ] || { $CPU $PY -I /home/smarton/chat-run/first.py $PIC $c > $O/$name-eq-first.txt.tmp 2>/dev/null && mv $O/$name-eq-first.txt.tmp $O/$name-eq-first.txt; }; } ;;
      e) [ $v = eq ] && { [ -s $O/$name-eq-first.txt ] || { $CPU $PY -I /home/smarton/chat-run/first.py $PIC $c > $O/$name-eq-first.txt.tmp 2>/dev/null && mv $O/$name-eq-first.txt.tmp $O/$name-eq-first.txt; }; }
         run $O/$name-$v-method.json $CPU $PY -I /home/smarton/chat-run/method.py $PIC $O/$name-$v-method.json.tmp $c
         echo "$name|x|4|$c" > $O/$name-$v.list
         run $O/$name-$v-pulse.jsonl $CPU $PY -I $P/t1438/pulse1432.py read $O/$name-$v-pulse.jsonl.tmp $O/$name-$v.list ;;
      t|emt) run $O/$name-$v-pulsew.json $CPU $PY -I $P/t1700/pulse1634c.py $P/t1438 $O/$name-$v-pulsew.json.tmp $c
         run $O/$name-$v-flicker.json $CPU $PY -I $P/t1700/flicker1634c.py $P/t1538 $O/$name-$v-flicker.json.tmp $c $c ;;
    esac
  done
  echo "eqmeas1745: $name $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  $P/harness/bin/ttp progress report result --key "eqm-$name" "equal-encode measures of $name" >/dev/null 2>&1
done < $EQ/jobs.tsv
echo "EQMEAS-END $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
