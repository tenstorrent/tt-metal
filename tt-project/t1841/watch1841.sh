#!/bin/bash
# watch1841.sh: on the project host, beside the authors' renders of task 1841: arm B (voice768, forward 1) on
# yyz2-d30u08 and arm A (voice, 6 forwards and the decode) on yyz2-d26u08 (job upd1841, folder
# /home/smarton/fasth3-t1841, since 00:35 PST 12-14). yyz2-c21u08 (job upc1841) is arm A's fall-back: it waits there
# for CPUs 8-31, which task 1792's render holds until about 04:00 PST. One ssh to each of the two boxes every 10
# minutes (a grep and a tail there): mirrors the arms' rows files and the logs' last lines into
# /home/smarton/fasth3/data/flash-voice-authors/watch and, every 110 minutes, when a log has moved since the last
# record, writes that evidence as a note and as progress of obligations o893 and o900 (point 2).
# Once arm A's transformer runs on yyz2-d26u08 (a block line in its log, or a saved forward) it puts, once, the empty
# stop file into our folder on yyz2-c21u08: the fall-back's wait then leaves with 75, so no second arm A starts.
# It starts nothing and stops nothing else. It ends when both jobs have ended (at most 25 h).
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; W=/home/smarton/fasth3/data/flash-voice-authors/watch; mkdir -p $W
RB=/mnt/raid/smarton/fasth3-t1841; AB=yyz2-d26u08; AJ=upd1841; RA=/home/smarton/fasth3-t1841; FB=yyz2-c21u08
last=${WATCH_LAST:-$(date +%s)}; prev=$(cat $W/last.txt 2> /dev/null)
box() {  # box <alias> <folder> <rows file> <detach name>: its rows, ==, its log's last line, ==, its job's exit code
  timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $1 "grep -H . $2/$3 2> /dev/null | sed 's#.*/rows-##'; echo ==; tail -c 600 $2/detach/$4.log 2> /dev/null | tr '\r' '\n' | grep . | tail -n 1 | cut -c1-200; echo ==; cat $2/detach/$4.rc 2> /dev/null; true"
}
part() { awk -v k=$1 '/^==$/ {n++; next} n == k'; }
for i in $(seq 150); do
  if ob=$(box yyz2-d30u08 $RB rows-voice768.txt chain1841) && oa=$(box $AB $RA rows-voice.txt $AJ); then
    { echo "$ob" | part 0; echo "$oa" | part 0; } > $W/rows.new && mv $W/rows.new $W/rows.txt
    lb=$(echo "$ob" | part 1 | tail -n 1 | tr -cd '[:print:]'); la=$(echo "$oa" | part 1 | tail -n 1 | tr -cd '[:print:]')
    rb=$(echo "$ob" | part 2 | tail -n 1 | tr -cd '0-9'); ra=$(echo "$oa" | part 2 | tail -n 1 | tr -cd '0-9')
    line="yyz2-d30u08: $lb | $AB: $la"
    echo "$line" > $W/last.txt; date -u +%FT%TZ > $W/seen; now=$(date +%s)
    k=$(grep -c '^voice.txt:forward' $W/rows.txt); kb=$(grep -c '^voice768.txt:forward' $W/rows.txt)
    if [ ! -e $W/fallback-stopped ] && { [ "$k" -ge 1 ] || echo "$la" | grep -q 'forward [0-9]*: block'; }; then
      timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $FB "touch $RB/stop" && {
        date -u +%FT%TZ > $W/fallback-stopped
        $TTP note "render: arm A's transformer runs on $AB ($la): the empty stop file is in our folder on $FB, so its waiting fall-back leaves and no second arm A starts" > /dev/null 2>&1; }
    fi
    if [ $((now - last)) -ge 6600 ] && [ -n "$lb$la" ] && [ "$line" != "$prev" ]; then
      ev="the authors' Flash voice renders: arm B (our picture size, yyz2-d30u08) $kb of 1 forwards saved, arm A (the authors' size, $AB) $k of 6; the logs' last lines: $line"
      $TTP note "render: $ev" > /dev/null 2>&1; a=$?
      $TTP obligation progress o893 "$ev" > /dev/null 2>&1; b=$?
      $TTP obligation progress o900 "point 2: $ev" > /dev/null 2>&1; c=$?
      echo "$(date -u +%FT%TZ) note rc=$a o893 rc=$b o900 rc=$c | $ev" >> $W/progress.log
      last=$now; prev=$line
    fi
    [ -n "$rb" ] && [ -n "$ra" ] && { echo "$rb $ra" > $W/ended; echo "watch1841: both jobs ended (yyz2-d30u08 rc=$rb, $AB rc=$ra)"; exit 0; }
  fi
  sleep 600
done
