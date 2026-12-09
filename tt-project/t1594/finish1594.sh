#!/bin/bash
# FastH3 task 1594: the step after chain1594.sh, with no model run. CPU and ssh only: it starts no device job.
#   finish1594.sh <the chain's rc file>
# It waits for the chain to end. Ended clean with the proof clip byte-equal to its blx04 twin: it writes PROOF.txt, posts
# the ROWS note, writes the READY marker on the box (ready1594.sh put), posts the READY note, and writes the task's
# hand-off to $D/RESULT.json (pass1594.sh hands it over). Safe to run twice: each step that is done is skipped.
# Exit: 0 READY written and the hand-off is there; 3 no rc file after 3 h; 4 the chain failed (first error line and the
# last 20 log lines are printed); 5 the proof clip's bytes differ, or there is no row; 6 the proof text failed;
# 7 the READY marker was not written; 8 READY written, but the seconds row is to be taken again (host load over 16).
set -uo pipefail
RC=${1:?the rc file of the chain}
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d26u08; T=/home/smarton/fasth3-d26u08
D=${T1594_D:-/home/smarton/fasth3/data/t1594}; H=$P/t1594; TTP=${T1594_TTP:-$P/harness/bin/ttp}   # the two overrides: tests only
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
CLIP=ex4s-n243-f6-e-s44; PL=flashon-d26
TIP=/home/smarton/fasth3/data/t1526/out/flashon-b21574/flashon-b21574-$CLIP.json   # blx04 job 366, tree ba296b215de6
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
report() { $TTP progress report "$1" --key d26-finish "$2" > /dev/null 2>&1 || true; }

for _ in $(seq 540); do [ -e $RC ] && break; sleep 20; done
[ -e $RC ] || { say "FINISH_NO: no rc file of the chain after 3 h ($RC)"; report stall "yyz2-d26u08: the chain has not ended after 3 h"; exit 3; }
rc=$(cat $RC)
if [ "$rc" != 0 ]; then
  last=$(ls -t $D/chain/[bp][0-9]*.log 2> /dev/null | head -n 1); tag=$(basename "${last%.log}")
  say "FINISH_NO: the chain ended rc=$rc (3 markers, 4 leaf build, 5 proof clip, 6 chips); last job $tag"
  echo "--- the chain's log, last 8 lines"; tail -n 8 ${RC%.rc}.log | cut -c1-300
  echo "--- $last, last 20 lines"; tail -n 20 "$last" | cut -c1-300
  echo "--- box log $T/jobs/$tag/flash.log: its first error line, then its last 20 lines"
  $SSH $BOX "grep -a -m 1 -n -E 'error|Error|FAILED|Traceback|refus' $T/jobs/$tag/flash.log | cut -c1-400; echo ...; tail -n 20 $T/jobs/$tag/flash.log | cut -c1-300"
  [ -s $D/ROWS.txt ] && { echo "--- ROWS.txt"; head -n 4 $D/ROWS.txt | cut -c1-300; }
  report failure "yyz2-d26u08: the chain ended rc=$rc, last job $tag: $(grep -a . "$last" | tail -n 1 | cut -c1-140)"
  exit 4
fi
if ! grep -aq '^BYTES_EQUAL ' $D/ROWS.txt 2> /dev/null; then
  say "FINISH_NO: the chain ended clean, but the proof clip is not byte-equal to its blx04 twin (or there is no row)"
  grep -a -E '^(BYTES_|PSNR_FRAMES|CPU_ONLY|LOAD)' $D/ROWS.txt 2> /dev/null | cut -c1-400
  grep -a '^{' $D/ROWS.txt 2> /dev/null | python3 -c '
import json, sys
for l in sys.stdin:
    r = json.loads(l); print(r.get("record"), r.get("job"), r.get("equal_to_twin"), r.get("latent_sha256"), r.get("frames_sha256"))'
  report failure "yyz2-d26u08: the proof clip ran, its bytes differ from the blx04 twin: $(grep -a -m 1 '^PSNR_FRAMES' $D/ROWS.txt 2> /dev/null | cut -c1-140)"
  exit 5
fi

out=$(python3 $H/finish1594.py proof $D/ROWS.txt $D/out/$PL/$PL-$CLIP.json $TIP $D 2>&1) || { say "FINISH_NO: proof text: $out"; report failure "yyz2-d26u08: bytes equal, the proof text failed"; exit 6; }
say "$out"
[ -e $D/rows.noted ] || { $TTP note "$(cat $D/ROWSNOTE.txt)" > /dev/null 2>&1 && touch $D/rows.noted; }

put=$($H/ready1594.sh put 2>&1); prc=$?
echo "$put" | tail -n 3 | cut -c1-300
{ [ $prc = 0 ] && echo "$put" | grep -q '^READY_PUT '; } || { say "FINISH_NO: ready1594.sh put rc=$prc"; report failure "yyz2-d26u08: proof bytes equal, the READY marker was not written (rc=$prc)"; exit 7; }
$SSH $BOX "test -s $T/READY" || { say "FINISH_NO: no READY file on the box"; report failure "yyz2-d26u08: no READY file on the box after the put"; exit 7; }
if [ ! -e $D/ready.noted ]; then
  $TTP note "READY: yyz2-d26u08, lane folder $T, marker file $T/READY (lock yyz2-d26u08). First job here: task #1561's checks, if it has not found another lane.
$(cat $D/READY.txt)" > /dev/null 2>&1 && touch $D/ready.noted
fi
(cd /home/smarton/fasth3/tt-metal && $P/harness/bin/tp-commit "tt-project: t1594 READY marker text of the yyz2-d26u08 lane

Co-Authored-By: Claude <noreply@anthropic.com>" tt-project/t1594/READY) 2>&1 | tail -n 1 | cut -c1-200
ev="READY marker $T/READY on yyz2-d26u08 written $(TZ=America/Toronto date '+%H:%M EST'); $(sed -n 2p $D/PROOF.txt | cut -c1-300)"
[ -e $D/receipt.done ] || { $TTP obligation receipt o634 "$ev" > $D/receipt.log 2>&1 && touch $D/receipt.done; }
report result "yyz2-d26u08 READY: $(echo "$put" | grep '^READY_PUT ' | cut -c1-120); proof bytes equal blx04's"

case $out in
  SECONDS_OK*) ;;
  *) say "FINISH_AGAIN: READY is written; the seconds row is to be taken again (1-minute host load over 16 or unread): $out"; exit 8 ;;
esac
python3 $H/finish1594.py result $D $D/READY.txt $D/RESULT.json.new && mv $D/RESULT.json.new $D/RESULT.json || { say "FINISH_NO: the hand-off text failed"; exit 6; }
say "FINISH_OK: READY on yyz2-d26u08, hand-off in $D/RESULT.json"
