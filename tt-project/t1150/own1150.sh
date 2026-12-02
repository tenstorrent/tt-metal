#!/bin/bash
# Task #1150 (launched from run 4207): tells the chat each pair of our own clips the minute both its clips exist.
# Model-free, opens no device. For each pair of TELL, once both clips are exported (the chains' post step), it builds
# the pair video, the stills, the method.py numbers, the script proof of each arm from its job log's load_switches=
# line, TABLE.txt and the page (page1150.sh: CPU, one at a time through fasth3-cpu), then posts the pair's text
# (post1150.py tell) with `ttp notify --severity normal` and writes $S/told/<pair>. The split's four one-off pairs are
# built without a post ($S/built/<pair>); when all six split arms are in, it posts the split by the numbers
# ($S/told/split). It files the own-pairs milestone receipt of o439 once the four pairs it asks for are in the chat
# with their proofs ok. It reads no still: the task's next run reads them and writes $S/read/<pair>.
# Ends when everything is told, or after OWN1150_MAX_S (6 h).
T=/home/smarton/fasth3/tt-metal/tt-project/t1150
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
OUT=/home/smarton/fasth3/private/four-defaults
S=/home/smarton/fasth3/data/t1150/own
TELL="own-m8-ex4 own-m8-alley own-v1t4-ex4 own-v1t4-alley split-ends own-v1t8-alley"
QUIET="split-ox split-og split-of split-oq"
MILE="own-m8-ex4 own-m8-alley own-v1t4-ex4 own-v1t4-alley"
mkdir -p $S/told $S/built $S/read $S/seen $S/tries
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
python3 -I -c '
import json, sys
c = json.load(open(sys.argv[1]))
for p in c["pairs"]:
    print(p["name"], c["clips"][p["a"]]["path"], c["clips"][p["b"]]["path"])
' $T/pairs1150.json > $S/pairs.txt.tmp && mv $S/pairs.txt.tmp $S/pairs.txt || exit 3
ready() {  # the pairs of TELL and QUIET with both clips exported and nothing said yet
  local n a b
  while read -r n a b; do
    case " $TELL $QUIET " in *" $n "*) ;; *) continue ;; esac
    [ ! -e $S/told/$n ] && [ ! -e $S/built/$n ] || continue
    [ -s "$a" ] && [ -s "$b" ] && printf '%s ' "$n"
  done < $S/pairs.txt
}
count() { ls $S/$1 2>/dev/null | grep -c . || true; }
proof_ok() { python3 -I -c '
import json, sys
p = json.load(open(sys.argv[1]))
sys.exit(0 if all(p.get(n, {}).get("ok") for n in sys.argv[2:]) else 1)' $OUT/pairs/proof.json "$@" 2>/dev/null; }
post() {  # post <marker> <text file>: the notify, and what became of it in the marker
  local rc=0
  "$TTP" notify --severity normal "$(cat "$2")" >> $S/own.log 2>&1 || rc=$?
  if [ $rc = 0 ]; then
    echo "notified $(now)" > "$1"
    "$TTP" progress report result --key "told-$(basename "$1")" "task 1150 pair $(basename "$1") in the chat: $2" >> $S/own.log 2>&1 || true
  else
    echo "notify failed rc=$rc $(now); text in $2" > "$1"
    "$TTP" note "task #1150: $(basename "$1") is made, its chat text is in $2 (the notify failed, rc $rc)" >> $S/own.log 2>&1 || true
  fi
}
end=$(( $(date +%s) + ${OWN1150_MAX_S:-21600} )); beat=$(date +%s)
while [ "$(date +%s)" -lt "$end" ]; do
  new=$(ready)
  if [ -n "$new" ]; then
    sleep 45; new=$(ready)  # the clips of one job are exported one after another
    echo "== $(now) building: $new" >> $S/own.log
    "$T/page1150.sh" "pairs $new" method proof index table "tell $new" >> $S/own.log 2>&1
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
    "$TTP" obligation progress o439 "task #1150 own pairs in the chat with paths and script proofs: $(ls $S/told | tr '\n' ' '); split arms built: $(ls $S/built | tr '\n' ' ')($(now))" >> $S/own.log 2>&1 || true
    "$TTP" obligation progress o423 "task #1150 pairs with the four off against as served, both clips ours, in the chat: $(ls $S/told | tr '\n' ' ')($(now)); table $OUT/TABLE.txt" >> $S/own.log 2>&1 || true
    beat=$(date +%s)
  fi
  if [ ! -e $S/told/split ] && [ -e $S/told/split-ends ] && [ "$(count built)" = 4 ]; then
    "$T/page1150.sh" tellsplit >> $S/own.log 2>&1
    if [ -s $OUT/pairs/tell-split.txt ]; then post $S/told/split $OUT/pairs/tell-split.txt
    else echo "no split text $(now): see $S/own.log" > $S/told/split; fi
  fi
  if [ ! -e $S/receipt-own-pairs ]; then
    ok=1; for n in $MILE; do grep -q '^notified' $S/told/$n 2>/dev/null || ok=0; done
    if [ $ok = 1 ] && proof_ok $MILE; then
      "$TTP" obligation receipt o439 "task #1150: the chat has the paths of four pairs with both clips ours, the four on against the four off from the same start noise (notifies of $(for n in $MILE; do printf '%s %s; ' $n "$(cut -d' ' -f2-3 $S/told/$n)"; done)ErosMax + Mystic 8 forwards and low-step ErosMax 4 forwards, hedgehog and alley); each arm proved by script from its job log's load_switches= line ($OUT/pairs/proof.json, all four ok); table $OUT/TABLE.txt" --milestone own-pairs >> $S/own.log 2>&1 \
        && echo "filed $(now)" > $S/receipt-own-pairs || echo "$(now) the receipt was refused: see above" >> $S/own.log
    fi
  fi
  [ "$(count told)" -lt 7 ] || break  # six pairs and the split
  if [ $(( $(date +%s) - beat )) -ge 5400 ]; then  # the obligations' progress line while the line is slow
    line=$(tt-device-mcp status 2>/dev/null | awk '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && /t1150/ { n++ } END { print n + 0 }')
    "$TTP" obligation progress o439 "task #1150 waits on blx04's line: $line of its jobs wait there; pairs told so far: $(ls $S/told | tr '\n' ' ')($(now))" >> $S/own.log 2>&1 || true
    "$TTP" obligation progress o423 "task #1150 waits on blx04's line: $line of its jobs wait there; pairs told so far: $(ls $S/told | tr '\n' ' ')($(now))" >> $S/own.log 2>&1 || true
    beat=$(date +%s)
  fi
  sleep 60
done
echo "== $(now) own1150 ends: told $(ls $S/told | tr '\n' ' '); built $(ls $S/built | tr '\n' ' ')" >> $S/own.log
