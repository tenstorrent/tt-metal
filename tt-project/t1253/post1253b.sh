#!/bin/bash
# task 1253: once chains e and f have ended, measures their stages (measure1253.py: exports, rows, crops) and runs
# first.py on the exports. Stage 4: 768x1344 at 4, 8, 15 s (chain e). Stage 5: 768x768 at 4, 8, 10, 15 s (chain f).
# Stages 6 and 7 are chain f's optional pairs (768x1344 at 10 s; 1344x768 at 10 s, timed): measured only when both
# records were kept. A chain that ended other than 0 has its pairs measured by hand. After a stage's measure the
# warm-up renders' lossless frames are removed (never measured). Ends when every stage was tried, or at $1 (epoch).
T=/home/smarton/fasth3/tt-metal/tt-project/t1253
O=/home/smarton/fasth3/data/t1253/out
V=/home/smarton/fasth3/data/t1253/out/v1t
C=/home/smarton/fasth3/private/two-pass-shapes/clips
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
UNTIL=${1:?epoch}
stage() {  # <chain> <n> <optional: 0|1> <exports...>
  local ch=$1 n=$2 opt=$3 rc e f=() miss; shift 3
  [ -e "$O/stage$n.tried" ] && return 0
  : > "$O/stage$n.tried"
  if [ "$(cat "$T/$ch.done")" != 0 ]; then echo "chain $ch ended $(cat "$T/$ch.done"): stage $n not measured"; return 0; fi
  miss=$(python3 -c "import json,sys,os; print(sum(not os.path.exists('$V/%s.json' % c) for p in json.load(open('$T/stage$n.json'))['pairs'] for c in p[1:]))")
  if [ "$miss" != 0 ]; then echo "stage $n: $miss records missing (optional $opt): not measured"; return 0; fi
  (cd "$T" && "$CPU" "$PY" -I measure1253.py "stage$n.json" "$O/stage$n-rows.json" > "$O/stage$n-block.tmp" 2> "$O/stage$n-measure.err")
  rc=$?
  echo "stage $n measure rc $rc"
  [ "$rc" = 0 ] && mv "$O/stage$n-block.tmp" "$O/stage$n-block.txt"
  for e in "$@"; do [ -e "$C/$e" ] && f+=("$C/$e"); done
  [ ${#f[@]} -gt 0 ] && "$CPU" "$PY" -I /home/smarton/chat-run/first.py "${f[@]}" > "$O/stage$n-first.txt" 2> "$O/stage$n-first.err"
  echo "stage $n first.py rc $? on ${#f[@]} exports"
  return 0
}
for i in $(seq 1 720); do  # four hours at most
  if [ -e "$T/e.done" ] && [ ! -e "$O/stage4.tried" ]; then
    stage e 4 0 erosmax-4s-768x1344-one-pass-f6-s44.mp4 erosmax-4s-768x1344-two-pass-f8-s44.mp4 erosmax-8s-768x1344-one-pass-f6-s44.mp4 erosmax-8s-768x1344-two-pass-f8-s44.mp4 erosmax-15s-768x1344-one-pass-f6-s44.mp4 erosmax-15s-768x1344-two-pass-f8-s44.mp4
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-4-768x1344-f6-eu-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-4-768x1344-f8-2p-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-8-768x1344-f6-eu-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-8-768x1344-f8-2p-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-15-768x1344-f6-eu-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-15-768x1344-f8-2p-s44-w.yuv
  fi
  if [ -e "$T/f.done" ] && [ ! -e "$O/stage5.tried" ]; then
    stage f 5 0 erosmax-4s-768x768-one-pass-f6-s44.mp4 erosmax-4s-768x768-two-pass-f8-s44.mp4 erosmax-8s-768x768-one-pass-f6-s44.mp4 erosmax-8s-768x768-two-pass-f8-s44.mp4 erosmax-10s-768x768-one-pass-f6-s44.mp4 erosmax-10s-768x768-two-pass-f8-s44.mp4 erosmax-15s-768x768-one-pass-f6-s44.mp4 erosmax-15s-768x768-two-pass-f8-s44.mp4
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-4-768x768-f6-eu-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-4-768x768-f8-2p-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-8-768x768-f6-eu-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-8-768x768-f8-2p-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-10-768x768-f6-eu-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-10-768x768-f8-2p-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-15-768x768-f6-eu-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-15-768x768-f8-2p-s44-w.yuv
  fi
  if [ -e "$T/f.done" ] && [ ! -e "$O/stage6.tried" ]; then
    stage f 6 1 erosmax-10s-768x1344-one-pass-f6-s44.mp4 erosmax-10s-768x1344-two-pass-f8-s44.mp4
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-10-768x1344-f6-eu-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-10-768x1344-f8-2p-s44-w.yuv
  fi
  if [ -e "$T/f.done" ] && [ ! -e "$O/stage7.tried" ]; then
    python3 -c "import json; a=json.load(open('$V/v1t-ex4s-10-1344x768-f8-2p-s44-cold.json')); b=json.load(open('$V/v1t-ex4s-10-1344x768-f8-2p-s44.json')); c=json.load(open('/home/smarton/fasth3/data/t1236/out/v1t/v1t-ex4s-10-f6-eu-s44.json')); d=json.load(open('$V/v1t-ex4s-10-1344x768-f6-eu-s44.json')); print('10 s 1344x768: timed two-pass latent equals the cold one:', a['latent_sha256'] == b['latent_sha256'], '; one pass latent equals task 1236:', c.get('latent_sha256') == d['latent_sha256'])" 2>&1 | tail -n 1
    stage f 7 1 erosmax-10s-1344x768-one-pass-f6-s44.mp4 erosmax-10s-1344x768-two-pass-f8-s44.mp4
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-10-1344x768-f6-eu-s44-w.yuv
    rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-10-1344x768-f8-2p-s44-w.yuv
  fi
  if [ -e "$O/stage4.tried" ] && [ -e "$O/stage5.tried" ] && [ -e "$O/stage6.tried" ] && [ -e "$O/stage7.tried" ]; then break; fi
  [ "$(date +%s)" -ge "$UNTIL" ] && break
  sleep 20
done
exit 0
