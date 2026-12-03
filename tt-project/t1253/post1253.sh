#!/bin/bash
# task 1253: once a chain has ended with rc 0, measures its stage (measure1253.py: exports, rows, crops) and runs
# first.py on the exports. Ends when both stages were tried, or stage 2 was and the time given as $1 (epoch) has passed.
T=/home/smarton/fasth3/tt-metal/tt-project/t1253
O=/home/smarton/fasth3/data/t1253/out
C=/home/smarton/fasth3/private/two-pass-shapes/clips
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
UNTIL=${1:?epoch}
stage() {  # <chain> <n> <exports...>
  local ch=$1 n=$2 rc e f=(); shift 2
  [ -e "$O/stage$n.tried" ] && return 0
  : > "$O/stage$n.tried"
  if [ "$(cat "$T/$ch.done")" != 0 ]; then echo "chain $ch ended $(cat "$T/$ch.done"): stage $n not measured"; return 0; fi
  (cd "$T" && "$CPU" "$PY" -I measure1253.py "stage$n.json" "$O/stage$n-rows.json" > "$O/stage$n-block.tmp" 2> "$O/stage$n-measure.err")
  rc=$?
  echo "stage $n measure rc $rc"
  [ "$rc" = 0 ] && mv "$O/stage$n-block.tmp" "$O/stage$n-block.txt"
  for e in "$@"; do [ -e "$C/$e" ] && f+=("$C/$e"); done
  [ ${#f[@]} -gt 0 ] && "$CPU" "$PY" -I /home/smarton/chat-run/first.py "${f[@]}" > "$O/stage$n-first.txt" 2> "$O/stage$n-first.err"
  echo "stage $n first.py rc $? on ${#f[@]} exports"
}
for i in $(seq 1 720); do  # four hours at most
  [ -e "$T/c.done" ] && stage c 2 erosmax-4s-1344x768-one-pass-f6-s44.mp4 erosmax-4s-1344x768-two-pass-f8-s44.mp4 \
    erosmax-8s-1344x768-one-pass-f6-s44.mp4 erosmax-8s-1344x768-two-pass-f8-s44.mp4 \
    erosmax-15s-1344x768-one-pass-f6-s44.mp4 erosmax-15s-1344x768-two-pass-f8-s44.mp4
  [ -e "$T/d.done" ] && stage d 3 erosmax-5s-768x1344-one-pass-f6-s44.mp4 erosmax-5s-768x1344-two-pass-f8-s44.mp4 \
    erosmax-6s-768x1344-one-pass-f6-s44.mp4 erosmax-6s-768x1344-two-pass-f8-s44.mp4 \
    erosmax-5s-768x768-one-pass-f6-s44.mp4 erosmax-5s-768x768-two-pass-f8-s44.mp4 \
    erosmax-6s-768x768-one-pass-f6-s44.mp4 erosmax-6s-768x768-two-pass-f8-s44.mp4 \
    erosmax-5s-1024x768-fallback-one-pass-f8-s44.mp4 erosmax-5s-768x1024-fallback-one-pass-f8-s44.mp4
  if [ -e "$O/stage2.tried" ]; then
    [ -e "$O/stage3.tried" ] && break
    [ "$(date +%s)" -ge "$UNTIL" ] && break
  fi
  sleep 20
done
exit 0
