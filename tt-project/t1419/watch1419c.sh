#!/bin/bash
# t1419 watcher 3 (run 5187). It posts nothing and runs no post step (watcher 2 does that). Each minute:
# (a) once blx04 job 516 has ended (it renders Parshwa's 4 s clips at his defaults through slot.mhf) it sets what
#     job 536 (chain p, label phf) renders: three 4 s clips on disk: slot.phf = the arm with his Sol switch on (phs);
#     fewer: nothing is set, job 536 goes on with his defaults. post/w3-516.done appears once watcher 2 has posted
#     every clip record on disk; it holds the number of 4 s clips at his defaults.
# (b) once job 536 has ended the same way: post/w3-536.done holds "<clips at his defaults> <clips with Sol on>".
# Stop: touch tt-project/t1419/w3.stop. Ends by itself after (b) or after 10 h.
T=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1419; R=$D/post
RM=$T/t1419/runm1419.sh
P4=ex4s-n107-f8-a-s44,ex4s-n107-f8-a-s42,ex4s-n107-f8-a-s43
END=$(( $(date +%s) + 36000 )); mkdir -p "$R/log"
say() { echo "$(date -u +%H:%M:%S) $*" >> "$R/log/w3.log"; }
count() { ls "$D"/out/*/*.json 2>/dev/null | wc -l; }
p4() { local n=0 s; for s in 44 42 43; do
    [ -s "$D/out/$1/$2-hf-ex4s-n107-f8-a-s$s.json" ] && [ -s "$D/out/$1/frames/$2-hf-ex4s-n107-f8-a-s$s.yuv" ] && n=$((n+1))
  done; echo $n; }
over() { local s; s=$(tt-device-mcp status -j "$1" 2>/dev/null | awk '/^Status:/{print $2; exit}')
  [ -n "$s" ] && [ "$s" != queued ] && [ "$s" != running ]; }
slot() { printf '%s\n' "$2" > "$T/t1419/.slot.$1.tmp" && mv "$T/t1419/.slot.$1.tmp" "$T/t1419/slot.$1"; }
posted() { [ "$(count)" = "$(cat "$R/w2.count" 2>/dev/null)" ]; }
say "start"
while [ "$(date +%s)" -lt "$END" ] && [ ! -e "$T/t1419/w3.stop" ]; do
  if [ ! -e "$R/w3-516.rule" ] && over 516; then
    n=$(p4 phf pshah)
    if [ "$n" = 3 ]; then slot phf "$RM f537e97173d1 phs 570 $P4 ex4s-n243-f8-a-s44"; say "job 516 over, Parshwa 4 s clips 3: slot.phf = Sol on"
    else say "job 516 over, Parshwa 4 s clips $n: job 536 stays on his defaults"; fi
    echo "$n" > "$R/w3-516.rule"
  fi
  if [ -e "$R/w3-516.rule" ] && [ ! -e "$R/w3-516.done" ] && posted; then cp "$R/w3-516.rule" "$R/w3-516.done"; say "w3-516.done"; fi
  if [ -e "$R/w3-516.rule" ] && [ ! -e "$R/w3-536.rule" ] && over 536; then
    echo "$(p4 phf pshah) $(p4 phs pshahsol)" > "$R/w3-536.rule"; say "job 536 over: $(cat "$R/w3-536.rule")"
  fi
  if [ -e "$R/w3-536.rule" ] && [ ! -e "$R/w3-536.done" ] && posted; then cp "$R/w3-536.rule" "$R/w3-536.done"; say "w3-536.done"; break; fi
  sleep 60
done
say "end"
