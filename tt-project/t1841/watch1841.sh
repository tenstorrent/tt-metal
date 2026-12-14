#!/bin/bash
# watch1841.sh: on the project host, beside the authors' render on yyz2-d30u08 (task 1841). One ssh every 10 minutes
# (a cat and a tail on the box): mirrors the two arms' rows files and the chain log's last line into
# /home/smarton/fasth3/data/flash-voice-authors/watch and, every 110 minutes, when the log has moved since the last
# record, writes that evidence as a note and as progress of obligations o893 and o900 (point 2). It ends when the
# render job has ended (at most 25 h). It starts and stops nothing.
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; R=/mnt/raid/smarton/fasth3-t1841; W=/home/smarton/fasth3/data/flash-voice-authors/watch; mkdir -p $W
last=${WATCH_LAST:-$(date +%s)}; prev=$(cat $W/last.txt 2> /dev/null)
for i in $(seq 150); do
  if out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "grep -H . $R/rows-voice768.txt $R/rows-voice.txt 2> /dev/null | sed 's#.*/rows-##'; echo ==; tail -c 600 $R/detach/chain1841.log 2> /dev/null | tr '\r' '\n' | grep . | tail -n 1 | cut -c1-200; echo ==; cat $R/detach/chain1841.rc 2> /dev/null; true"); then
    echo "$out" | sed '/^==$/,$d' > $W/rows.new && mv $W/rows.new $W/rows.txt
    line=$(echo "$out" | awk '/^==$/ {n++; next} n == 1' | tail -n 1 | tr -cd '[:print:]')
    rc=$(echo "$out" | awk '/^==$/ {n++; next} n == 2' | tail -n 1 | tr -cd '0-9')
    echo "$line" > $W/last.txt; date -u +%FT%TZ > $W/seen; now=$(date +%s)
    if [ $((now - last)) -ge 6600 ] && [ -n "$line" ] && [ "$line" != "$prev" ]; then
      k=$(grep -c '^voice.txt:forward' $W/rows.txt); kb=$(grep -c '^voice768.txt:forward' $W/rows.txt)
      ev="the authors' Flash voice render on yyz2-d30u08: arm B (our picture size) $kb of 1 forwards saved, arm A (the authors' size) $k of 6; its log's last line: $line"
      $TTP note "render: $ev" > /dev/null 2>&1; a=$?
      $TTP obligation progress o893 "$ev" > /dev/null 2>&1; b=$?
      $TTP obligation progress o900 "point 2: $ev" > /dev/null 2>&1; c=$?
      echo "$(date -u +%FT%TZ) note rc=$a o893 rc=$b o900 rc=$c | $ev" >> $W/progress.log
      last=$now; prev=$line
    fi
    [ -n "$rc" ] && { echo "$rc" > $W/ended; echo "watch1841: the render job ended rc=$rc"; exit 0; }
  fi
  sleep 600
done
