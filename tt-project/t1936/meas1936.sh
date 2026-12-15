#!/bin/bash
# Task 1936, detached on the project host: measures by itself what the device jobs bring, so a wake reads rows.
#   lane clips (om-f3-gbh02, <Q>/f302/out/<label>/*-k25.mp4, *-rawwin.mp4): shim1936.sh, the exported clips first,
#     then lane1936.sh (the table's measures from the exported clips)
#   blx04 clips (<Q>/out/arms/frames-*.npy): measure1936.sh after each job end (a new line in chain-steps.log)
# One CPU batch at a time, each under fasth3-cpu. After each batch the time goes into <Q>/meas.done (probe1936.sh
# passes when that is newer than <Q>/probe.seen). Ends with 75 after CAP seconds.
Q=/home/smarton/fasth3/data/t1936; P=/home/smarton/fasth3/tt-metal/tt-project; K=$P/t1936
CAP=${CAP:-21600}; T0=$(date +%s); sb=0; [ -r $Q/meas.blx04 ] && sb=$(cat $Q/meas.blx04)
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
todo() {   # clips of kind $2 in folder $1 that have no shim line yet
  local n=0 f
  for f in "$1"/*-$2.mp4; do [ -e "$f" ] || continue; grep -q "^$(basename "$f") " "$1/shim.txt" 2> /dev/null || n=$((n + 1)); done
  echo $n
}
while :; do
  [ $(( $(date +%s) - T0 )) -ge "$CAP" ] && { say "MEAS_CAP after $CAP s"; exit 75; }
  did=
  for d in $Q/f302/out/*/; do
    d=${d%/}; [ -d "$d" ] || continue
    for kind in k25 rawwin; do
      n=$(todo "$d" $kind); [ "$n" -gt 0 ] || continue
      say "MEAS lane ${d##*/}: $n $kind clips to read"
      $P/harness/bin/fasth3-cpu env SHIM_ONLY=$kind PATH="$PATH" bash $K/shim1936.sh "$d" 2>&1 | tail -n 2
      [ "$(todo "$d" $kind)" -lt "$n" ] || { say "MEAS_STUCK lane ${d##*/} $kind: no new line"; sleep 600; }
      date +%s > $Q/meas.done; did=1
    done
    np=$(ls "$d"/post-*.ok 2> /dev/null | wc -l)   # then the table's measures of the folder (lane1936.sh)
    if [ "$np" -gt 0 ] && [ "$np" != "$(cat "$d/lane.n" 2> /dev/null)" ]; then
      say "MEAS lane ${d##*/}: table measures of $np clips"
      $P/harness/bin/fasth3-cpu env PATH="$PATH" bash $K/lane1936.sh "$d" 2>&1 | tail -n 4
      echo "$np" > "$d/lane.n"; date +%s > $Q/meas.done; did=1
    fi
  done
  nb=0; [ -r $Q/chain-steps.log ] && nb=$(wc -l < $Q/chain-steps.log)
  if [ "$nb" -gt "$sb" ]; then
    say "MEAS blx04: chain-steps.log has $nb lines"
    $P/harness/bin/fasth3-cpu env PATH="$PATH" bash $K/measure1936.sh 2>&1 | tail -n 3
    sb=$nb; echo $sb > $Q/meas.blx04; date +%s > $Q/meas.done; did=1
  fi
  [ -n "$did" ] || sleep 60
done
