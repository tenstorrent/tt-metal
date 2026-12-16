#!/bin/bash
# Task 1936, detached on the project host: the mechanical end of the om-f3-gbh02 lanes, so no model run waits for them.
#   1. lane t1936 (noise-lo, noise-hi, upscale-plain): once chain t1936-f302i has ended and the lane's measures are in:
#      seconds.txt (parts1936.py --lane) and a ROWS note (note1936.py).
#   2. each speed-off part alone (so-accurate t1936soa, so-hifi4 t1936soh, so-vae64 t1936sov): once its 3 clips are
#      measured (or chain t1936-f302k has ended): the parts view (parts1936.py) and a ROWS note.
#   3. the sheets of both (sheet1936.sh under fasth3-cpu), page1936.py, a ROWS note with the page's path; a first
#      time at SHEET_AT with what is there (the sheet is promised for 17:00-17:30 PST), again when all is in.
# A step that is done has a file in <Q>/after/ and is not repeated. A note that could not be sent stays in
# <Q>/after/unsent-*.txt. Ends 0 when all is done, 75 after CAP seconds. Figures only; the verdict is not this script's.
Q=/home/smarton/fasth3/data/t1936; O=$Q/f302/out; P=/home/smarton/fasth3/tt-metal/tt-project; K=$P/t1936
PAGE=/home/smarton/fasth3/private/t1936-erosmax-aliasing; A=$Q/after
RCI=$P/state/runs/7694/t1936-f302i.rc; RCK=$P/state/runs/7715/t1936-f302k.rc
CAP=${CAP:-16200}; T0=$(date +%s); mkdir -p $A
SHEET_AT=${SHEET_AT:-$(TZ=America/Los_Angeles date -d '17:05' +%s)}
PARTS="soa:so-accurate soh:so-hifi4 sov:so-vae64"
TAIL="Each beside the base clips of the same box (om-f3-gbh02, tree ba296b215de6); steady = not the first clips of a process; not a clean timing row."
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
measured() {  # the folder's clips all have their table measures (meas1936.sh writes lane.n after lane1936.sh)
  local n; n=$(ls "$1"/post-*.ok 2> /dev/null | wc -l); [ "$n" -gt 0 ] && [ "$n" = "$(cat "$1/lane.n" 2> /dev/null)" ]
}
one() {  # one note: under 900 characters or not sent; unsent text is kept
  local rc
  if [ ${#1} -lt 900 ]; then ttp note "$1" > $A/note.out 2>&1; rc=$?; else rc=90; fi
  say "NOTE rc $rc (${#1} chars): ${1:0:140}"
  [ $rc = 0 ] || printf '%s\n' "$1" > $A/unsent-$(date +%s%N).txt
}
send() {  # stdin: notes separated by a line ----
  local n= l
  while IFS= read -r l || [ -n "$l" ]; do
    if [ "$l" = ---- ]; then one "$n"; n=; else n=$n$l; fi
  done
  [ -n "$n" ] && one "$n"
}
sheets() {  # what exists is kept by sheet1936.sh, so a second call only adds
  $P/harness/bin/fasth3-cpu bash $K/sheet1936.sh $O/t1936 $PAGE/om-f3-gbh02 2>&1 | tail -n 1
  [ -d $Q/parts/t1936 ] && $P/harness/bin/fasth3-cpu bash $K/sheet1936.sh $Q/parts/t1936 $PAGE/om-f3-gbh02-parts 2>&1 | tail -n 1
  python3 -I $K/page1936.py $PAGE 2>&1 | tail -n 1
}
say "after1936 starts; first sheet note at $(TZ=America/Los_Angeles date -d @$SHEET_AT '+%H:%M PST')"
while :; do
  [ $(( $(date +%s) - T0 )) -ge "$CAP" ] && { say "AFTER_CAP after $CAP s"; exit 75; }
  if [ ! -e $A/lane ] && [ -e $RCI ] && measured $O/t1936; then
    n=$(ls $O/t1936/post-*.ok | wc -l)
    python3 -I $K/parts1936.py --lane $O/t1936 > $A/lane.log 2>&1; say "LANE seconds rc $? ($n clips)"
    python3 -I $K/note1936.py $O/t1936 "ROWS t1936 $(now), om-f3-gbh02 lane, $n of 18 clips (its jobs were stopped by users' jobs and sent again; chain rc $(cat $RCI))." --tail "$TAIL" noise-lo noise-hi upscale-plain | send
    touch $A/lane; ttp progress report result --key after-lane "om-f3-gbh02 lane: rows and seconds of noise-lo, noise-hi, upscale-plain sent ($n clips)" > /dev/null 2>&1
  fi
  for pn in $PARTS; do
    p=${pn%%:*}; name=${pn#*:}; d=$O/t1936$p
    [ -e $A/part-$p ] && continue
    n=$(ls $d/post-*.ok 2> /dev/null | wc -l)
    if measured $d && { [ "$n" -ge 3 ] || [ -e $RCK ]; }; then
      args=; for qn in $PARTS; do [ -s $O/t1936${qn%%:*}/shim.txt ] && args="$args ${qn#*:}=$O/t1936${qn%%:*}"; done
      python3 -I $K/parts1936.py $O/t1936 $args > $A/part-$p.log 2>&1; say "PART $name view rc $? ($n clips)"
      python3 -I $K/note1936.py $Q/parts/t1936 "ROWS t1936 $(now), om-f3-gbh02, speed-off part alone, a job of its own ($n of 3 clips; parts run in the reverse order of yyz2-c21u08)." --tail "$TAIL" $name | send
      touch $A/part-$p; ttp progress report result --key after-$p "om-f3-gbh02: rows and seconds of $name alone sent ($n clips)" > /dev/null 2>&1
    elif [ "$n" = 0 ] && [ -e $RCK ]; then
      say "PART $name: the chain has ended (rc $(cat $RCK)) and the part has no clip"; echo none > $A/part-$p
    fi
  done
  all=1; for x in lane part-soa part-soh part-sov; do [ -e $A/$x ] || all=; done
  if [ -n "$all" ]; then
    sheets
    one "ROWS t1936 $(now). Sheet, all lanes in: $PAGE/index.html (the rule; per box the rows table and the seconds; base | arm side by side with difference videos under; 3x crops of teeth and sweater as video and stills; date, box, commit per lane). Lanes: blx04, om-f3-gbh02 (arms and the three speed-off parts), yyz2-c21u08 (arms and the three parts). The clips are also in /home/smarton/relayer-momo/em4."
    touch $A/sheet; ttp progress report result --key after-sheet "sheet with all lanes written" > /dev/null 2>&1
    say "AFTER done"; exit 0
  fi
  if [ ! -e $A/sheet-first ] && [ "$(date +%s)" -ge "$SHEET_AT" ]; then
    sheets
    miss=; [ -e $A/lane ] || miss="$miss the last clips of noise-lo, noise-hi, upscale-plain;"
    for pn in $PARTS; do [ -e $A/part-${pn%%:*} ] || miss="$miss ${pn#*:};"; done
    one "ROWS t1936 $(now). Sheet so far: $PAGE/index.html (the rule; per box the rows table and the seconds; base | arm side by side with difference videos under; 3x crops of teeth and sweater as video and stills; date, box, commit per lane). In: blx04, yyz2-c21u08 (arms and the three speed-off parts), om-f3-gbh02 as far as rendered. Still to come on om-f3-gbh02, behind users' jobs on that box:$miss the page is written again when they are in."
    touch $A/sheet-first; ttp progress report result --key after-sheet-first "sheet written with the lanes rendered so far" > /dev/null 2>&1
  fi
  sleep 60
done
