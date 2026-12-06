#!/bin/sh
# task 1388: prints the VBench block (g) of the two-pass arms D, F, G (tables a31t, f24, f24t) once their
# scoring lists have ended and run 5010's post step has rewritten the tables. Read-only. Exit 1 while they score.
V=/home/smarton/fasth3/private/blur-olderos/twopass
[ -e "$V/log/post-q3b.done" ] || { echo "t1388: the VBench lists of arms D, F, G still score"; exit 1; }
for a in a31t f24 f24t; do
  echo "== TABLE-$a.txt"
  grep -A6 '^(g)' "$V/TABLE-$a.txt" | cut -c1-240
done
[ -s "$V/vb/q7a-ex4fl-10-f24-s42-raw.q.log" ] ||
  echo "F seed 42: the fast dimensions' log is empty; rescore: tt-project/harness/bin/fasth3-score --list $V/vb/list-a31t_f24_f24t-42_43_44-fast.txt"
exit 0
