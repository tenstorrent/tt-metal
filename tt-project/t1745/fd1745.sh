#!/bin/bash
# fd1745.sh: order 5176, Console's side of the Flash first-forward-dense row. Console's clips measured with task 1736's
# scripts and areas (tt-project/t1700/qual1700.sh's calls, all read only): first+last = /home/smarton/chat-run/method.py
# (static_text, static_leaves) and t1438/pulse1432.py read (still amp); text `mo` = t1700/flicker1634c.py (still area,
# own mask) and t1700/pulse1634c.py (whole frame). On the clip encoded once like our rows (enc) and, for information,
# on the delivered file (del). CPU only, each call under fasth3-cpu, python -I; no device.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/console-lines; M=$D/measures
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png
say() { echo "fd1745: $* $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; }
run() { # run OUT cmd...: skip when OUT is there; the script writes OUT.tmp, renamed on success
  local out=$1; shift
  [ -s "$out" ] && return 0
  if "$@"; then mv "$out.tmp" "$out"; else say "FAILED $out"; rm -f "$out.tmp"; fi
}
for v in enc del; do
  : > $M/fd-pulse-ttc-e-$v.list
  for s in 44 42 43; do
    n=ttc-lx-ex4s-e-s$s; t=ttc-lx-mos-t-s$s
    if [ $v = enc ]; then c=$D/enc/$n.mp4; ct=$D/enc/$t.mp4; else c=$D/clips/$n/$n.mp4; ct=$D/clips/$t/$t.mp4; fi
    echo "$n|console-lightx2v|4|$c" >> $M/fd-pulse-ttc-e-$v.list
    say "method $n $v";  run $M/fd-method-$n-$v.json  $CPU $PY -I /home/smarton/chat-run/method.py $PIC $M/fd-method-$n-$v.json.tmp $c
    say "pulsew $t $v";  run $M/fd-pulsew-$t-$v.json  $CPU $PY -I $P/t1700/pulse1634c.py $P/t1438 $M/fd-pulsew-$t-$v.json.tmp $ct
    say "flicker $t $v"; run $M/fd-flicker-$t-$v.json $CPU $PY -I $P/t1700/flicker1634c.py $P/t1538 $M/fd-flicker-$t-$v.json.tmp $ct $ct
  done
  say "pulse e $v"; run $M/fd-pulse-ttc-e-$v.jsonl $CPU $PY -I $P/t1438/pulse1432.py read $M/fd-pulse-ttc-e-$v.jsonl.tmp $M/fd-pulse-ttc-e-$v.list
  [ -s $M/fd-pulse-ttc-e-$v.jsonl ] && $PY -I $P/t1438/pulse1432.py table $M/fd-pulse-ttc-e-$v.jsonl > $M/fd-pulse-ttc-e-$v.table.txt 2>&1
done
say FD-END
