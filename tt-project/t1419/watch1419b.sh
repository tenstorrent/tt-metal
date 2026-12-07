#!/bin/bash
# t1419 watcher 2 (run 5175; replaces watch1419.sh, whose notes ran over the 1,100-character cap and went out
# before the look at crops). It posts nothing. Each minute:
# (a) once blx04 job 511 has ended (it renders Parshwa's 4 s clips through slot.b) it sets what job 516 renders
#     through slot.mhf: three clips on disk: the Sol-on arm stays; one or two: Parshwa's plan again; none: slot.mhf
#     is set aside (516 renders main's 10 s clips) and the wake reads job 511's log;
# (b) when clip records are new on disk and the newest is over 90 s old, it runs post1419.sh and writes
#     post/table-n107.txt and post/table-n243.txt; post/w2-511.done appears after (a) and that post step.
# Stop: touch tt-project/t1419/w2.stop. Ends by itself after 12 h.
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1419; R=$D/post
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; RM=$T/t1419/runm1419.sh
P4=ex4s-n107-f8-a-s44,ex4s-n107-f8-a-s42,ex4s-n107-f8-a-s43
P10=ex4s-n243-f8-a-s44,ex4s-n243-f8-a-s42,ex4s-n243-f8-a-s43
END=$(( $(date +%s) + 43200 )); mkdir -p "$R/log"
say() { echo "$(date -u +%H:%M:%S) $*" >> "$R/log/w2.log"; }
count() { ls "$D"/out/*/*.json 2>/dev/null | wc -l; }
p4() { local n=0 s; for s in 44 42 43; do
    [ -s "$D/out/phf/pshah-hf-ex4s-n107-f8-a-s$s.json" ] && [ -s "$D/out/phf/frames/pshah-hf-ex4s-n107-f8-a-s$s.yuv" ] && n=$((n+1))
  done; echo $n; }
over() { local s; s=$(tt-device-mcp status -j "$1" 2>/dev/null | awk '/^Status:/{print $2; exit}')
  [ -n "$s" ] && [ "$s" != queued ] && [ "$s" != running ]; }
slot() { printf '%s\n' "$2" > "$T/t1419/.slot.$1.tmp" && mv "$T/t1419/.slot.$1.tmp" "$T/t1419/slot.$1"; }
last=$(cat "$R/w2.count" 2>/dev/null || echo 0); say "start, records posted so far: $last"
while [ "$(date +%s)" -lt "$END" ] && [ ! -e "$T/t1419/w2.stop" ]; do
  if [ ! -e "$R/w2-511.rule" ] && over 511; then
    n=$(p4)
    case $n in
      3) say "job 511 over, Parshwa 4 s clips 3: slot.mhf kept" ;;
      0) [ ! -e "$T/t1419/slot.mhf" ] || mv "$T/t1419/slot.mhf" "$T/t1419/slot.mhf.off"; say "job 511 over, no Parshwa clip: slot.mhf set aside" ;;
      *) slot mhf "$RM f537e97173d1 phf 570 $P4 $P10"; say "job 511 over, Parshwa 4 s clips $n: slot.mhf = Parshwa's plan" ;;
    esac
    echo "$n" > "$R/w2-511.rule"
  fi
  c=$(count); new=$(ls -t "$D"/out/*/*.json 2>/dev/null | head -1)
  if [ "$c" != "$last" ] && [ -n "$new" ] && [ $(( $(date +%s) - $(stat -c %Y "$new") )) -gt 90 ]; then
    say "records $last -> $c: post step"
    flock "$R/w2.post.lock" bash "$T/t1419/post1419.sh" > "$R/log/post-w2.out" 2>&1; say "post step rc $?"
    for k in n107 n243; do
      "$PY" -I "$T/t1419/table1419.py" $k > "$R/.table-$k.tmp" 2>&1; mv "$R/.table-$k.tmp" "$R/table-$k.txt"
    done
    last=$c; echo "$c" > "$R/w2.count"
  fi
  if [ -e "$R/w2-511.rule" ] && [ ! -e "$R/w2-511.done" ] && [ "$(count)" = "$last" ]; then
    cp "$R/w2-511.rule" "$R/w2-511.done"; say "w2-511.done"
  fi
  sleep 60
done
say "end"
