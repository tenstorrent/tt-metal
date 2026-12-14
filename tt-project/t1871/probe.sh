#!/bin/bash
# FastH3 task 1871: read-only wake probe. Exit 0 when a watched Flash result file has arrived that
# tt-project/t1871/handled.txt does not list yet and the clock is past tt-project/t1871/notbefore
# (so arrivals come in batches), or when the clock is past tt-project/t1871/backstop. Exit 1 else.
D=$(cd "$(dirname "$0")" && pwd)
T=$(cd "$D/.." && pwd)
ROWS=/home/smarton/fasth3/data/flash-authors-ref/rows
CMP=/home/smarton/fasth3/data/flash-drift/t1843/cmp
WATCH=/home/smarton/fasth3/data/flash-voice-authors/watch
LIGHT=/home/smarton/fasth3/data/lightx2v-block-read
CLIP=/home/smarton/fasth3/data/flash-drift/t1843/rows/clip-bf16-vs-fp32.txt
RECIPE=/home/smarton/fasth3/private/flash-handover/SOL-RECIPE-COMPARE.md
now=$(date +%s)
nb=$(cat "$D/notbefore" 2>/dev/null || echo 0)
bs=$(cat "$D/backstop" 2>/dev/null || echo 0)
new=""
have() { grep -qxF "$1" "$D/handled.txt" 2>/dev/null; }
for f in "$ROWS/fl4-forwards.txt" "$ROWS"/bf16-flicker/fl4-*.txt "$ROWS/fl-forwards.txt" \
         "$ROWS"/bf16-flicker/fl-*.txt "$ROWS"/fl*-clip-*.txt \
         "$CMP/halves-f1-hifi4mid-vs-abf16.txt" "$CMP/OK-refend" \
         "$CLIP" "$RECIPE" "$LIGHT"/*.txt "$LIGHT"/dev/*/DONE-f1 \
         "$LIGHT"/tables/T-blocks-all.* "$T"/t1883/RULE.txt "$T"/t1883/rows/flicker-fair.txt \
         "$T"/t1876/*TABLE* "$T"/t1876/*RESULT*; do
  [ -e "$f" ] || continue
  have "$f" || new="$new $(basename "$f")"
done
# task 1841's compare rows: one line per compare; handled.txt holds "rows.txt:<lines read>"
n=$(wc -l < "$WATCH/rows.txt" 2>/dev/null || echo 0)
r=$(sed -n 's/^rows.txt://p' "$D/handled.txt" 2>/dev/null | tail -1)
[ "${n:-0}" -gt "${r:-0}" ] && new="$new rows.txt:$n"
if [ -n "$new" ] && [ "$now" -ge "$nb" ]; then echo "t1871: arrived:$new"; exit 0; fi
if git -C /home/smarton/fasth3/tt-metal merge-base --is-ancestor 51eee973fb44 origin/ltx-rt && \
   [ "$(git -C /home/smarton/fasth3/tt-metal rev-parse origin/ltx-rt)" != "51eee973fb449df1c46e680ec9c3f71b4b3f0f6b" ]; then
  echo "t1871: task 1846 reached ltx-rt; read its commit"
  exit 0
fi
if [ "$bs" -gt 0 ] && [ "$now" -ge "$bs" ]; then echo "t1871: backstop reached; arrived:${new:- none}"; exit 0; fi
echo "t1871: waiting for task 1841 arm A's full voice result; task 1846 has not landed"
exit 1
