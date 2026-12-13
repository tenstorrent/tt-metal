#!/bin/bash
# eqcons1745.sh: Console's text ex4 clips (ttc-lx-ex4s-t, the row 4 pair) flicker and pulse, as delivered and once encoded
# (crf 17), with the scripts fd1745.sh uses for the text `mo` clips; the files fd1745.sh did not make. CPU only, fasth3-cpu, python -I.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/console-lines; M=$D/measures
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
run() { local out=$1; shift; [ -s "$out" ] && return 0; if "$@"; then mv "$out.tmp" "$out"; else echo "eqcons1745: FAILED $out"; rm -f "$out.tmp"; fi; }
for v in del enc; do for s in 44 42 43; do
  t=ttc-lx-ex4s-t-s$s; if [ $v = enc ]; then c=$D/enc/$t.mp4; else c=$D/clips/$t/$t.mp4; fi
  [ -s $c ] || { echo "eqcons1745: no $c"; continue; }
  run $M/fd-pulsew-$t-$v.json  $CPU $PY -I $P/t1700/pulse1634c.py $P/t1438 $M/fd-pulsew-$t-$v.json.tmp $c
  run $M/fd-flicker-$t-$v.json $CPU $PY -I $P/t1700/flicker1634c.py $P/t1538 $M/fd-flicker-$t-$v.json.tmp $c $c
  echo "eqcons1745: $t $v $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
done; done
echo EQCONS-END
