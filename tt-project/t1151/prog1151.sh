#!/bin/bash
# Task 1151: reports each finished device job (a new line in <chain>.ran) to the progress log and to
# obligations o413 and o440, model-free, so they stay on time while the chains wait on the blx04 broker.
# Ends when after1151.sh has written after1151.done, or after 15 h.
D=/home/smarton/fasth3/tt-metal/tt-project/t1151
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
S=$D/prog1151.seen; touch "$S"
end=$(( $(date +%s) + 15*3600 ))
while [ "$(date +%s)" -lt "$end" ]; do
  for f in "$D"/*.ran; do
    [ -e "$f" ] || continue
    n=$(basename "$f" .ran)
    for id in $(sort -u "$f"); do
      grep -qx "$n.$id" "$S" && continue
      echo "$n.$id" >> "$S"
      what="task 1151 chain $n: blx04 broker job $id ended ($(tail -n 1 "$D/$n.results" 2>/dev/null)); output /home/smarton/fasth3/data/t1151/out/$n"
      "$TTP" progress report result --key "t1151.$n.$id" "$what"
      "$TTP" obligation --task 1151 progress o413 "$what"
      "$TTP" obligation --task 1151 progress o440 "$what"
    done
  done
  [ -e "$D/after1151.done" ] && exit 0
  sleep 60
done
exit 0
