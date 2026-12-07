#!/usr/bin/env bash
# READY1459 task 1431's post step, adapted for label v1tp (arms S, B7, B8) by scratch/adapt_post.py
# post1459.sh <label>: after a job of task #1459. measure1459.py post (raw exports, the colour-over-diff videos,
# stills, one rows file a clip), then the model's table (RULE.txt R1-R8 of every arm against S and P). Run through
# harness/bin/fasth3-cpu (one process at a time for the task, nice 19, CPUs 16-23). A clip that has its rows is skipped.
set -u
L=${1:?label}
D=$(cd "$(dirname "$0")" && pwd)
R=${T1459_R:-/home/smarton/fasth3/data/t1459}
T=${T1459_X:-/home/smarton/fasth3/private/head-dip/t1459}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
O=$R/out/$L
if [ "$L" = v1td ]; then
  # ErosMax motion scene (ex2): motion1459.py scene (m1-m5 rows, sheets, exports) on the seeds that have S, B1 and the
  # dense clip, then the near-copy count (m6) on every seed that has S and B1. The worker reads and judges the rows.
  S3=; C=
  for s in 44 43 42; do
    [ -s "$O/$L-ex2s-10-f8-2p-s$s.json" ] && [ -s "$O/$L-ex2s-10-f8-2k-s$s.json" ] || continue
    c="ErosMotion-s$s:S=$L-ex2s-10-f8-2p-s$s,B1=$L-ex2s-10-f8-2k-s$s"
    if [ -s "$O/$L-ex2s-10-f8-lc-s$s.json" ]; then S3="$S3,$s"; c="$c,P=$L-ex2s-10-f8-lc-s$s"; fi
    C="$C $c"
  done
  [ -n "$C" ] || { echo "POST1459 $L: no seed has S and B1 under $O"; exit 0; }
  rc=0
  if [ -n "$S3" ]; then
    "$PY" -I "$D/motion1459.py" scene ErosMax $L lc "${S3#,}" > "$T/scene-ErosMax.log" 2>&1 || { rc=1; echo "POST1459 $L scene: failed ($(tail -1 "$T/scene-ErosMax.log" | cut -c1-200))"; }
  fi
  "$PY" -I "$D/motion1459.py" copies ErosMax-motion $C > "$T/copies-ErosMax-motion.log" 2>&1 || { rc=1; echo "POST1459 $L copies: failed ($(tail -1 "$T/copies-ErosMax-motion.log" | cut -c1-200))"; }
  echo "POST1459 $L: scene seeds ${S3#,} -> $T/rows-motion-$L.txt; near-copy count -> $T/rows-copies-ErosMax-motion.txt (rc $rc)"
  exit $rc
fi
case "$L" in v1t | v1tb | v1tc | v1ts | v1tp) M=ErosMax ;; mys | mysb) M=Mystic ;; *) echo "POST1459 unknown label $L"; exit 3 ;; esac
[ -d "$O" ] || { echo "POST1459 no folder $O"; exit 3; }
# while a job of this task is on the device this waits (at most 20 minutes): its load is kept out of that job's
# seconds per clip (R8 reads them)
n=0
while [ $n -lt 40 ] && [ -z "${T1459_NOWAIT:-}" ] && tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r' | grep -q 't1459/run1459'; do
  n=$((n + 1)); sleep 30
done
"$PY" -I "$D/measure1459.py" post "$O" || { echo "POST1459 post failed for $L"; exit 1; }
n=$(ls "$T"/rows/*.json 2>/dev/null | grep -c . || true)
echo "POST1459 rows ok $L: $n clips"
"$PY" -I "$D/measure1459.py" table $M > "$T/table-$M.log" 2>&1 || { echo "POST1459 table $M: rc $? ($(tail -1 "$T/table-$M.log" | cut -c1-200))"; exit 1; }
echo "POST1459 table $M: $T/rows-$M.txt"
# the table's R1 column and verdict lines go to this log under the prefix AUTO, never as a note (update of 12:28 PST
# 12-07): the worker posts a ROWS note only after it has read the rows and the crops
if [ -z "${T1459_NONOTE:-}" ]; then
  r1=$(awk '/^R1 dip/ { r = 1; next } /^$/ { r = 0 } r && !/^  arm/' "$T/rows-$M.txt" | awk -F '   +' '{ printf "%s: %s; ", $1, $2 }' | tr -s ' ')
  vd=$(awk '/^Verdict lines/ { r = 1; next } /^$/ { r = 0 } r' "$T/rows-$M.txt" | tr -s ' ' | tr '\n' ';')
  sd=$(head -1 "$T/rows-$M.txt" | sed -n 's/.*seeds \([0-9 ]*\);.*/\1/p')
  msg="AUTO head-dip $M: automatic, after job label $L, not yet read by the worker. R1 dip D, px down in frames 1-8, seeds $sd (raw export | lossless | against the start picture):$r1 Verdict lines:${vd:- none yet} Table: $T/rows-$M.txt"
  printf '%s\n' "$msg" | head -c 1090; echo
fi
if [ "$L" = v1tp ]; then
	# RULE.txt Addendum 8: B7 and B8 beside S on the pan (m1-m6) and on the hedgehog (m6, the motion of frames 1-4),
	# with task 1431's S, B6 and P of the same start noise (read only), then the saturation rows
	for sc in ex2 ex4; do
		"$PY" -I "$D/motion1459.py" cmp ErosMax-partial "$L" $sc 44,43,42 > "$T/cmp-$sc-$L.log" 2>&1 ||
			echo "POST1459 cmp $sc failed for $L: $(tail -n 2 "$T/cmp-$sc-$L.log" | head -c 300)"
	done
	"$PY" -I "$D/sat1459.py" > "$T/sat-ErosMax.log" 2>&1 || echo "POST1459 sat failed: $(tail -n 1 "$T/sat-ErosMax.log" | head -c 300)"
fi
ttp progress report result --key "post-$L-$n" "task 1459 post step $L: $n clips measured, table $T/rows-$M.txt" > /dev/null 2>&1 || true
exit 0
