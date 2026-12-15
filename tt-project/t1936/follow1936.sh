#!/bin/bash
# Task 1936: follows the chain. Whenever new clips of the chain's jobs are on disk (frames are renamed into place
# whole), and once more after the chain has ended (<chain rc file> exists), it runs the measures (measure1936.sh:
# exports, rows, first frames, background pairs, table) and the sheet's videos and crops (sheet1936.sh) on what is
# there. Both skip what is done, so each pass costs only the new clips. CPU only, each pass through fasth3-cpu
# (nice 19, 4 threads, cores 16-23). Ends by itself after the pass that follows the chain's end.
#   ttp detach follow1936 --step none --idle-ok "waits on the chain's clips" -- bash follow1936.sh <chain rc file>
set -u
R=/home/smarton/fasth3/tt-metal; Q=/home/smarton/fasth3/data/t1936; K=$R/tt-project/t1936
P=/home/smarton/fasth3/private/t1936-erosmax-aliasing
RC=$1; seen=0; pass=0
while :; do
  end=0; [ -e "$RC" ] && end=1
  n=$(ls "$Q"/out/arms/frames-*-s4?.npy "$Q"/out/speedoff/frames-base-s4?.npy 2>/dev/null | wc -l)
  if [ "$n" -gt "$seen" ]; then
    pass=$((pass + 1)); echo "T1936 FOLLOW pass $pass: $n clips at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
    "$R/tt-project/harness/bin/fasth3-cpu" bash "$K/measure1936.sh"; echo "T1936 FOLLOW measure rc $?"
    "$R/tt-project/harness/bin/fasth3-cpu" bash "$K/sheet1936.sh" "$Q/clips" "$P"; echo "T1936 FOLLOW sheet rc $?"
    seen=$n; echo "$pass $n $(TZ=America/Los_Angeles date +%H:%M:%S) PST" > "$Q/follow.pass"
    continue
  fi
  [ "$end" = 1 ] && break
  sleep 60
done
echo "T1936 FOLLOW done: $pass passes, $seen clips, chain rc $(cat "$RC" 2>/dev/null)"
