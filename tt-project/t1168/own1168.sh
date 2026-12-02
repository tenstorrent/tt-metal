#!/bin/bash
# Task #1168 (launched from run 4259): tells the chat each pair the minute both its clips exist. Model-free, opens no
# device. For each pair of TELL, once both clips are exported (the chains' post step), it builds the pair video (each
# clip's difference video directly under it, one encode), the stills, the method.py numbers, the script proof of each
# arm from its job log's load_switches= line, TABLE.txt and the page (page1168.sh: CPU, one at a time through
# fasth3-cpu), then posts the pair's text (post1168.py tell) with `ttp notify --severity normal` and writes
# $S/told/<pair>. The pairs of QUIET (the new arm against the four off) are built in the same pass without a post of
# their own ($S/built/<pair>): their numbers are in the text of the pair that names them. It reads no still: the
# task's next run reads them and writes $S/read/<pair>.
# Ends when every pair of TELL is told, or when the sequence of jobs ended and nothing is left to build, or after
# OWN1168_MAX_S (8 h).
T=/home/smarton/fasth3/tt-metal/tt-project/t1168
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
OUT=/home/smarton/fasth3/private/four-defaults
S=/home/smarton/fasth3/data/t1168/own
TELL="m8-qkv-s44 m8-s42 v1t-qx-on m8-qkv-s42"
QUIET="m8-qkv-off-s44 v1t-qx-off m8-qkv-off-s42"
mkdir -p $S/told $S/built $S/read $S/seen $S/tries
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
python3 -I -c '
import json, sys
c = json.load(open(sys.argv[1]))
for p in c["pairs"]:
    print(p["name"], c["clips"][p["a"]]["path"], c["clips"][p["b"]]["path"])
' $T/pairs1168.json > $S/pairs.txt.tmp && mv $S/pairs.txt.tmp $S/pairs.txt || exit 3
ready() {  # the pairs of TELL and QUIET with both clips exported and nothing said yet
  local n a b
  while read -r n a b; do
    case " $TELL $QUIET " in *" $n "*) ;; *) continue ;; esac
    [ ! -e $S/told/$n ] && [ ! -e $S/built/$n ] || continue
    [ -s "$a" ] && [ -s "$b" ] && printf '%s ' "$n"
  done < $S/pairs.txt
}
jobs_ran() { cat $T/*.ran 2>/dev/null | sort -u | tr '\n' ' '; }
post() {  # post <marker> <text file>: the notify, and what became of it in the marker
  local rc=0
  "$TTP" notify --severity normal "$(cat "$2")" >> $S/own.log 2>&1 || rc=$?
  if [ $rc = 0 ]; then
    echo "notified $(now)" > "$1"
    "$TTP" progress report result --key "told-$(basename "$1")" "task 1168 pair $(basename "$1") in the chat: $2" >> $S/own.log 2>&1 || true
  else
    echo "notify failed rc=$rc $(now); text in $2" > "$1"
    "$TTP" note "task #1168: pair $(basename "$1") is made, its chat text is in $2 (the notify failed, rc $rc)" >> $S/own.log 2>&1 || true
  fi
}
end=$(( $(date +%s) + ${OWN1168_MAX_S:-28800} )); beat=$(date +%s)
while [ "$(date +%s)" -lt "$end" ]; do
  over=no; [ -e $T/seq.ended ] && over=yes  # read before ready(): a clip exported before the sequence ended is seen below
  new=$(ready)
  if [ -n "$new" ]; then
    sleep 45; new=$(ready)  # a job's export may still be writing
    echo "== $(now) building: $new" >> $S/own.log
    "$T/page1168.sh" "pairs $new" method proof index table "tell $new" >> $S/own.log 2>&1
    for n in $new; do
      if [ ! -s $OUT/pairs/$n.mp4 ]; then  # the pair was not built: three tries, then the next run looks
        echo x >> $S/tries/$n
        if [ "$(grep -c . $S/tries/$n)" -ge 3 ]; then
          case " $QUIET " in *" $n "*) m=$S/built/$n ;; *) m=$S/told/$n ;; esac
          echo "build failed three times $(now): see $S/own.log" > $m
        fi
        continue
      fi
      case " $QUIET " in *" $n "*) echo "built $(now)" > $S/built/$n; continue ;; esac
      if [ -s $OUT/pairs/tell-$n.txt ]; then post $S/told/$n $OUT/pairs/tell-$n.txt
      else echo "built $(now), no chat text: see $S/own.log" > $S/told/$n; fi
    done
    line="pairs made: $(for n in $new; do printf '%s ' $OUT/pairs/$n.mp4; done)(blx04 jobs $(jobs_ran)); in the chat by script: $(ls $S/told | tr '\n' ' '); table $OUT/TABLE.txt ($(now))"
    "$TTP" note "task #1168 $line" >> $S/own.log 2>&1 || true
    "$TTP" obligation progress o423 "task #1168 second look at the four speed defaults on the low-step files: $line" >> $S/own.log 2>&1 || true
    beat=$(date +%s)
    continue
  fi
  left=0; for n in $TELL; do [ -e $S/told/$n ] || left=$((left + 1)); done
  [ $left -gt 0 ] || break
  [ $over = no ] || break  # the sequence ended and every pair whose clips exist is built
  if [ $(( $(date +%s) - beat )) -ge 5400 ]; then  # the obligation's progress line while the line is slow
    q=$(tt-device-mcp status 2>/dev/null | awk '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && /t1168/ { n++ } END { print n + 0 }')
    line="waits on blx04's line ($q of its jobs wait there; jobs ended so far: $(jobs_ran)); pairs in the chat so far: $(ls $S/told | tr '\n' ' ')($(now)); log $T/../state/runs/4259/seq.log"
    "$TTP" note "task #1168 $line" >> $S/own.log 2>&1 || true
    "$TTP" obligation progress o423 "task #1168 $line" >> $S/own.log 2>&1 || true
    beat=$(date +%s)
  fi
  sleep 60
done
echo "== $(now) own1168 ends: told $(ls $S/told | tr '\n' ' '); built $(ls $S/built | tr '\n' ' ')" >> $S/own.log
