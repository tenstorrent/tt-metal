#!/bin/bash
# Posts one `ROWS tabfirst:` note per proven cell, model-free, while the chain runs. A cell is noted once
# (rows/<tag>.noted). rowsnote.sh dry prints the notes and marks nothing. Ends when all.sh's rc file exists and
# every proven cell is noted, or after 6 h.
D=$(cd "$(dirname "$0")" && pwd)
RC=${RC:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/7563/t1925-all.rc}
dry=$1
name() { case $1 in
  lxvs) echo "LightX2V voice + first + last 10 s" ;; lxfl) echo "LightX2V first + last 10 s" ;;
  lxtext) echo "LightX2V text 10 s" ;; eros) echo "ErosMax first + last 10 s as served" ;;
  fltext) echo "Flash text 10 s" ;; mem15) echo "LightX2V voice + first + last 15 s (memory)" ;; esac; }
row() {  # the last clip row of an arm that compiled nothing
  grep "^CLIP $1 p[0-9]* arm $2 " $D/proof.log | grep "kernels compiled 0 " | tail -1 |
    sed -E "s/^CLIP [a-z0-9]+ (p[0-9]+) arm ([a-z]+) sha ([0-9a-f]+) sound ([0-9a-f]+) wall_s ([0-9.]+) kernels compiled 0 ([A-Z]+) \| (.*)$/order \2 (pass \1): clip \3 \/ sound \4, \6, \5 s, 0 kernels compiled, log '\7'/"
}
once() {
  for tag in lxvs lxfl lxtext eros fltext mem15; do
    grep -q "^CELL $tag PASS" $D/proof.log 2>/dev/null || continue
    [ -e $D/rows/$tag.noted ] && continue
    jobs=$(cat $D/broker/$tag-p*.job.last 2>/dev/null | grep -oE '[0-9]+' | paste -sd' ')
    if [ $tag = mem15 ]; then
      txt="ROWS tabfirst: memory-15s, $(name $tag), tables-first head 1f1a3ed0714e, serving's device set, capture-first, ran to its end with the resident tables allocated at the build: $(row $tag first). Broker jobs on yyz2-d30u08: $jobs."
    else
      txt="ROWS tabfirst: $(name $tag), tables-first head 1f1a3ed0714e, serving's device set, both start orders equal to the list. $(row $tag lazy). $(row $tag first)."
      [ $tag = lxvs ] && txt="$txt The order first row is also the proof of that start order on a head that holds the hang fix, and memory-10s: it ran to its end with the tables allocated first."
      txt="$txt Broker jobs on yyz2-d30u08: $jobs."
    fi
    if [ -n "$dry" ]; then echo "${#txt}: $txt"; continue; fi
    [ ${#txt} -lt 900 ] || txt="${txt:0:890}"
    ttp note "$txt" > /dev/null 2>&1 && touch $D/rows/$tag.noted
  done
}
[ -n "$dry" ] && { once; exit 0; }
end=$(( $(date +%s) + 21600 ))
while [ "$(date +%s)" -lt $end ]; do
  once
  [ -e $RC ] && { once; break; }
  sleep 120
done
