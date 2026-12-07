#!/usr/bin/env bash
# READY1431
# post1431.sh <label>: after a job of task #1431. measure1431.py post (raw exports, the colour-over-diff videos,
# stills, one rows file a clip), then the model's table (RULE.txt R1-R8 of every arm against S and P). Run through
# harness/bin/fasth3-cpu (one process at a time for the task, nice 19, CPUs 16-23). A clip that has its rows is skipped.
set -u
L=${1:?label}
D=$(cd "$(dirname "$0")" && pwd)
R=${T1431_R:-/home/smarton/fasth3/data/t1431}
T=${T1431_X:-/home/smarton/fasth3/private/head-dip/t1431}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
O=$R/out/$L
if [ "$L" = v1td ]; then
  # ErosMax motion scene (ex2): motion1431.py scene (m1-m5 rows, sheets, exports) on the seeds that have S, B1 and the
  # dense clip, then the near-copy count (m6) on every seed that has S and B1. The worker reads and judges the rows.
  S3=; C=
  for s in 44 43 42; do
    [ -s "$O/$L-ex2s-10-f8-2p-s$s.json" ] && [ -s "$O/$L-ex2s-10-f8-2k-s$s.json" ] || continue
    c="ErosMotion-s$s:S=$L-ex2s-10-f8-2p-s$s,B1=$L-ex2s-10-f8-2k-s$s"
    if [ -s "$O/$L-ex2s-10-f8-lc-s$s.json" ]; then S3="$S3,$s"; c="$c,P=$L-ex2s-10-f8-lc-s$s"; fi
    C="$C $c"
  done
  [ -n "$C" ] || { echo "POST1431 $L: no seed has S and B1 under $O"; exit 0; }
  rc=0
  if [ -n "$S3" ]; then
    "$PY" -I "$D/motion1431.py" scene ErosMax $L lc "${S3#,}" > "$T/scene-ErosMax.log" 2>&1 || { rc=1; echo "POST1431 $L scene: failed ($(tail -1 "$T/scene-ErosMax.log" | cut -c1-200))"; }
  fi
  "$PY" -I "$D/motion1431.py" copies ErosMax-motion $C > "$T/copies-ErosMax-motion.log" 2>&1 || { rc=1; echo "POST1431 $L copies: failed ($(tail -1 "$T/copies-ErosMax-motion.log" | cut -c1-200))"; }
  echo "POST1431 $L: scene seeds ${S3#,} -> $T/rows-motion-$L.txt; near-copy count -> $T/rows-copies-ErosMax-motion.txt (rc $rc)"
  exit $rc
fi
case "$L" in v1t | v1tb | v1tc | v1ts) M=ErosMax ;; mys | mysb) M=Mystic ;; *) echo "POST1431 unknown label $L"; exit 3 ;; esac
[ -d "$O" ] || { echo "POST1431 no folder $O"; exit 3; }
# while a job of this task is on the device this waits (at most 20 minutes): its load is kept out of that job's
# seconds per clip (R8 reads them)
n=0
while [ $n -lt 40 ] && [ -z "${T1431_NOWAIT:-}" ] && tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r' | grep -q 't1431/run1431'; do
  n=$((n + 1)); sleep 30
done
"$PY" -I "$D/measure1431.py" post "$O" || { echo "POST1431 post failed for $L"; exit 1; }
n=$(ls "$T"/rows/*.json 2>/dev/null | grep -c . || true)
echo "POST1431 rows ok $L: $n clips"
"$PY" -I "$D/measure1431.py" table $M > "$T/table-$M.log" 2>&1 || { echo "POST1431 table $M: rc $? ($(tail -1 "$T/table-$M.log" | cut -c1-200))"; exit 1; }
echo "POST1431 table $M: $T/rows-$M.txt"
# a short automatic note of the table's R1 column and verdict lines (the worker reads and judges the rows at its wake)
if [ -z "${T1431_NONOTE:-}" ]; then
  r1=$(awk '/^R1 dip/ { r = 1; next } /^$/ { r = 0 } r && !/^  arm/' "$T/rows-$M.txt" | awk -F '   +' '{ printf "%s: %s; ", $1, $2 }' | tr -s ' ')
  vd=$(awk '/^Verdict lines/ { r = 1; next } /^$/ { r = 0 } r' "$T/rows-$M.txt" | tr -s ' ' | tr '\n' ';')
  sd=$(head -1 "$T/rows-$M.txt" | sed -n 's/.*seeds \([0-9 ]*\);.*/\1/p')
  msg="ROWS head-dip $M auto (1/1): automatic, after job label $L, not yet read by the worker of [task #1431](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1431). R1 dip D, px down in frames 1-8, seeds $sd (raw export | lossless | against the start picture):$r1 Verdict lines:${vd:- none yet} Table: $T/rows-$M.txt"
  if [ -n "${T1431_NOTE_DRY:-}" ]; then printf '%s\n' "$msg" | head -c 1090; echo; else ttp note "$(printf '%s' "$msg" | head -c 1090)" > /dev/null 2>&1 || true; fi
fi
if [ "$L" = v1ts ]; then
  # arm B6 (token 2j, MINIMAX_H3_FIRST_LATENT_HOLD=small) on the motion scene, against job v1td's S, B1 and dense
  # clips of the same start noise: the near-copy count (m6), then the scene rows (m1-m5) with B6 in the B1 column.
  C=; S3=
  for s in 44 43 42; do
    [ -s "$O/$L-ex2s-10-f8-2j-s$s.json" ] || continue
    # S of the same job where it rendered one (RULE.txt Addendum 7; job 592's S then stands beside it as S5), else job 592's
    if [ -s "$O/$L-ex2s-10-f8-2p-s$s.json" ]; then SS="S=$L-ex2s-10-f8-2p-s$s,S5=v1td-ex2s-10-f8-2p-s$s"; else SS="S=v1td-ex2s-10-f8-2p-s$s"; fi
    C="$C ErosMotion-s$s:$SS,B1=v1td-ex2s-10-f8-2k-s$s,B6=$L-ex2s-10-f8-2j-s$s,P=v1td-ex2s-10-f8-lc-s$s"; S3="$S3,$s"
  done
  for s in 44 43 42; do
    [ -s "$O/$L-ex4s-10-f8-2j-s$s.json" ] && [ -s "$O/$L-ex4s-10-f8-2p-s$s.json" ] || continue
    C="$C EroHedgehog-s$s:S=$L-ex4s-10-f8-2p-s$s,B6=$L-ex4s-10-f8-2j-s$s"
  done
  if [ -n "$C" ]; then
    "$PY" -I "$D/motion1431.py" copies ErosMax-motion-small $C > "$T/copies-ErosMax-motion-small.log" 2>&1 ||
      echo "POST1431 $L copies: failed ($(tail -1 "$T/copies-ErosMax-motion-small.log" | cut -c1-200))"
    T1431_SCENE_BASE=v1td T1431_SCENE_B=2j "$PY" -I "$D/motion1431.py" scene ErosMax-small $L lc "${S3#,}" > "$T/scene-ErosMax-small.log" 2>&1 ||
      echo "POST1431 $L scene: failed ($(tail -1 "$T/scene-ErosMax-small.log" | cut -c1-200))"
    echo "POST1431 $L: near-copy count -> $T/rows-copies-ErosMax-motion-small.txt; scene rows (B6 in the B1 column) -> $T/rows-motion-$L.txt"
  fi
  # saturation rows of message id 3815 (every ErosMax clip under clips/, B6 with them): rows-sat-ErosMax.txt
  "$PY" -I "$D/sat1431.py" > "$T/sat-ErosMax.log" 2>&1 || echo "POST1431 $L saturation: failed ($(tail -1 "$T/sat-ErosMax.log" | cut -c1-200))"
fi
ttp progress report result --key "post-$L-$n" "task 1431 post step $L: $n clips measured, table $T/rows-$M.txt" > /dev/null 2>&1 || true
exit 0
