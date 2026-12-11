#!/bin/bash
# Task 1495: once fetch1495p.sh has all frames of an arm here and checked (<ARM>/FRAMES), make the rows and the look of
# the finished clip with rows1495.py (through fasth3-cpu: 4 threads, nice 19) -> <ARM>/ROWS, or <ARM>/ROWS-FAILED.
# It decides nothing and never writes <ARM>/CLIP. usage: after1495.sh ARM TAG FETCH_RC_FILE [OTHER.mp4]
set -u
ARM=$1; TAG=$2; FRC=$3; OTHER=${4:-}
D=${T1495_DATA:-/home/smarton/fasth3/data/t1495}/$ARM
R=/home/smarton/fasth3/tt-metal
for i in $(seq 1 1440); do
  [ -e "$D/FRAMES" ] && break
  [ -e "$FRC" ] && { echo "the fetch ended (rc $(cat "$FRC")) with no $D/FRAMES" | tee "$D/ROWS-FAILED"; exit 1; }
  sleep 30
done
[ -e "$D/FRAMES" ] || { echo "no $D/FRAMES after 12 h" | tee "$D/ROWS-FAILED"; exit 1; }
cd "$R" || exit 1
mkdir -p "$D/rows"
timeout 3000 tt-project/harness/bin/fasth3-cpu "$R/python_env/bin/python" -I tt-project/t1495/rows1495.py \
  "$D/out/frames" "$D/rows" "$TAG" $OTHER > "$D/rows.log" 2>&1
rc=$?
if [ "$rc" = 0 ] && [ -s "$D/rows/rows-$TAG.json" ]; then
  echo "$(TZ=America/Toronto date +'%m-%d %H:%M EST'): rows-$TAG.json and the look sheets are in $D/rows" > "$D/ROWS"
  "$R/tt-project/harness/bin/ttp" progress report result --key "$ARM-rows" "arm $ARM: rows and look sheets made from all 243 frames" > /dev/null 2>&1 || true
else
  echo "rows1495.py ended with rc $rc: $(tail -n 3 "$D/rows.log" | cut -c1-300)" > "$D/ROWS-FAILED"
fi
exit "$rc"
