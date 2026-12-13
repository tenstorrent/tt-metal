#!/bin/bash
# pic1736.sh [<arm, default sol6>]: the picture lines of fl1736-<arm> against fl1736-stock by task 1700's rule, unchanged:
# the rows job (CPU measures on the lane box under its lock, tools of task 1700), the rule table, the VBench list
# (fasth3-score only), the background sheet and the look sheet. Run detached; a run again resumes (the rows job adopts,
# fasth3-score skips scored clips). Marker lines: PIC1736_ROWS rc, PIC1736_RULE, PIC1736_VB rc, PIC1736_END rc.
set -u
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=/home/smarton/fasth3/data/flash-sol
ARM=fl1736-${1:-sol6}; BASE=fl1736-stock; PAIR=$ARM-vs-$BASE; CASE=${2:-mos-n243-f6-t}; K=$(echo "$CASE" | sed -E "s/-f[468]-/-fx-/")
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') pic1736: $*"; }
rep() { "$P/harness/bin/ttp" progress report result --key "$1" "$2" > /dev/null 2>&1 || true; }   # keeps obligation o692 on time
cd "$G" || exit 2
rc=1
for i in 1 2 3 4 5 6 7 8; do
  ROWS1736_FF_MAX=210 ROWS1700_LANE=yyz2-d35u02 T1700_SEEDS="44 42 43" bash "$P/t1736/rows1736.sh" "$ARM" "$BASE" "$CASE"; rc=$?
  say "rows try $i rc $rc"
  [ $rc -eq 7 ] || [ $rc -eq 75 ] || [ $rc -eq 6 ] || [ $rc -eq 4 ] || break
  sleep 90          # 7: send again; 75: the box is held by another job; 6: the job still runs there, the same call adopts it
done
say "PIC1736_ROWS rc=$rc"
rep rows-$ARM "picture-line rows job of $PAIR ended rc $rc ($D/post/QUAL-$PAIR.txt)"
[ $rc -eq 0 ] || exit $rc
T=$D/post/QUAL-$PAIR.txt
[ "$CASE" = mos-n243-f6-t ] || { cp -p "$T" "$D/post/QUAL-$PAIR-$CASE.txt"; T=$D/post/QUAL-$PAIR-$CASE.txt; }   # the text table of the pair keeps its name
RT=$D/post/RULE-$PAIR.txt; [ "$CASE" = mos-n243-f6-t ] || RT=$D/post/RULE-$PAIR-$CASE.txt
# sol6lofi: its clips equal sol6 by bytes (sha256, seeds 42-44, job d): the lines are sol6's, no rows job and no VBench of its own.
[ "$ARM" != sol6lofi ] || { echo "$(TZ=America/Los_Angeles date +%T) PST pic1736: sol6lofi clips equal sol6 by bytes: skipped, lines are sol6's"; echo "PIC1736_END rc=0"; exit 0; }
python3 -I "$P/t1700/scatter1700.py" --allow "$P/t1700/ALLOW-rule.json" "$T" > "$RT"; r=$?
say "PIC1736_RULE rc=$r: $(grep -m1 -E 'OVER the allowance|within the allowance' "$T" "$RT" 2> /dev/null | cut -c1-200)"
rep rule-$ARM "rule table of $PAIR: $RT"
# VBench: the raw clips the rows job wrote, imaging quality and motion smoothness on each seed, both arms
mkdir -p "$D/post/vb" "$D/post/vbclips"; L=$D/post/vb/vb-list-$ARM${2:+-$CASE}.txt; : > "$L.tmp"; miss=0
for lab in $BASE $ARM; do for s in 44 42 43; do
  src=$(ls "$D/post/$PAIR/clips/$lab-$K-s$s-raw.mp4" "$D/post/$PAIR/clips/$lab-$CASE-s$s-raw.mp4" 2> /dev/null | head -n 1)
  [ -s "${src:-/nonexistent}" ] || { say "no scoring clip for $lab seed $s"; miss=1; continue; }
  n=$(basename "$src"); cp -p "$src" "$D/post/vbclips/$n"
  echo "$D/post/vbclips/$n $lab${2:+-$CASE}-s$s-fast subject_consistency,background_consistency,imaging_quality $D/post/vb/$lab${2:+-$CASE}-s$s-fast.log" >> "$L.tmp"
  echo "$D/post/vbclips/$n $lab${2:+-$CASE}-s$s-ms motion_smoothness $D/post/vb/$lab${2:+-$CASE}-s$s-ms.log" >> "$L.tmp"
done; done
mv "$L.tmp" "$L"
python3 "$P/t1736/bgsheet1736.py" > "$D/post/bgsheet-$ARM.out" 2>&1; say "bgsheet rc=$?"
python3 "$P/t1736/look1736.py" > "$D/post/look-$ARM.out" 2>&1; say "look rc=$?: $(tail -n 1 "$D/post/look-$ARM.out" | cut -c1-160)"
v=0
[ -z "${PIC1736_NOVB:-}" ] || { say "PIC1736_NOVB: rule table only, VBench on the next call"; exit 0; }
if [ -s "$L" ]; then "$P/harness/bin/fasth3-score" --list "$L"; v=$?; fi
say "PIC1736_VB rc=$v, rows with a VB line: $(grep -l '^VB ' "$D"/post/vb/$BASE-s*.log "$D"/post/vb/$ARM-s*.log 2> /dev/null | wc -l) of $(wc -l < "$L"), clips missing: $miss"
rep vb-$ARM "VBench list of $PAIR ended rc $v ($D/post/vb/)"
say "PIC1736_END rc=0"
