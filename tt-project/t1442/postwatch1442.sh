#!/bin/bash
# t1442 post watch: runs the CPU post step (post1442.sh: exports, diff videos, measures, crops, pairs, pulse rows,
# table) whenever a new complete clip of chains cL, cH or cLo is on disk or one of them ended, and exits after the
# last chain's clips are measured. Measures and exports only: no row is quoted from it before the looks at the crops
# and diff videos.
#   ttp detach --idle-ok "waits on the blx04 broker" postwatch1442 -- bash tt-project/t1442/postwatch1442.sh
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1442; DD=/home/smarton/fasth3/data/t1442
R=/home/smarton/fasth3/private/eros-adapters; CHAINS="cL cH cLo"; YUV=376233984
mkdir -p $R/log
clips() {  # the complete clips: a record beside its lossless frames
  for j in $DD/out/L/*-ex4fl-10-*.json $DD/out/Lo/*-ex4fl-10-*.json $DD/out/H/*-ex4fl-10-*.json; do
    [ -e "$j" ] || continue
    y=${j%.json}.yuv; n=$(basename "$j" .json)
    # complete: the lossless frames at full size, or the export made from them (the frames are deleted once the rows
    # are written, message id 3804)
    { [ -e "$y" ] && [ "$(stat -c %s "$y")" = $YUV ]; } || [ -s "$R/clips/$n-raw.mp4" ] || continue
    echo "$n"
  done
}
ended() { for N in $CHAINS; do [ -e $D/$N.done ] && printf '%s ' "$N"; done; }
last=$(cat $R/log/postwatch.sig 2>/dev/null); k=0
while :; do
  e=$(ended); c=$(clips | sort | tr '\n' ' '); sig="$c| $e"
  if [ "$sig" != "$last" ]; then
    k=$((k + 1))
    bash $D/post1442.sh > $R/log/post-run.out 2>&1
    n=$(ls $R/clips 2>/dev/null | grep -c -- '-raw.mp4$')
    for N in $e; do
      [ -e $R/log/post-$N.done ] && continue
      TZ=America/Los_Angeles date '+%F %T %Z' > $R/log/post-$N.done
      $T/harness/bin/ttp progress report result --key "post.$N" "task #1442 post step after chain $N: $n clips exported and measured under $R (TABLE.txt); rows are quoted only after the looks" > /dev/null 2>&1 || true
    done
    if [ -n "$c" ]; then
      $T/harness/bin/ttp obligation progress o569 "task #1442: $n adapter clips of the ErosMax 50-step file exported and measured, $R/TABLE.txt ($(TZ=America/Los_Angeles date '+%H:%M PST')); rows wait for the looks" > /dev/null 2>&1 || true
    fi
    last=$sig; printf '%s\n' "$sig" > $R/log/postwatch.sig
  fi
  all=1; for N in $CHAINS; do [ -e $R/log/post-$N.done ] || all=0; done
  [ $all = 0 ] || exit 0
  sleep 60
done
