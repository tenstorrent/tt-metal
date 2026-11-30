#!/bin/bash
# t1029: the chat agent's shimmer measure (/home/smarton/chat-run/shimmer.py, read only) on the clips this task
# compares, once each exists, through fasth3-cpu (4 threads, nice 19). No model run.
#   1. after tf1029.sh's forward-4 part ($X/ready): the clip of the reference's forward 4 from the device's own
#      input, and the device's 4 s clip -> $X/shimmer.jsonl
#   2. after post1029.sh's end ($D/parity4.ready): the free-running reference's clip -> $D/deliver4/shimmer.jsonl
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; O=$D/out/4dd5215c522c-dump; X=$D/tf4
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; S=/home/smarton/chat-run/shimmer.py
say() { echo "[shim1029] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
shim() {  # out file, clips: one JSON line a clip, each with its clip's name
  local out=$1 c; shift
  for c in "$@"; do
    [ -s "$c" ] || { say "no clip $c"; continue; }
    grep -qs "\"$(basename $c)\"" $out && continue
    $P/harness/bin/fasth3-cpu $PY $S "$c" 2> $out.err | tail -1 | sed "s|^{|{\"clip\": \"$(basename $c)\", |" >> $out
  done
  say "$out: $(wc -l < $out 2>/dev/null) lines"
}
n=0; until [ -e $X/ready ]; do n=$((n + 1)); [ $n -le 480 ] || { say "no $X/ready after 4 h"; break; }; sleep 30; done
[ -e $X/ready ] && shim $X/shimmer.jsonl $X/deliver/reference-fwd4-4s-fwd4.mp4 $O/dev4a.mp4
n=0; until [ -e $D/parity4.ready ]; do n=$((n + 1)); [ $n -le 960 ] || { say "no $D/parity4.ready after 8 h"; exit 1; }; sleep 30; done
shim $D/deliver4/shimmer.jsonl $D/deliver4/reference-4s.mp4 $O/dev4a.mp4
say "done"
