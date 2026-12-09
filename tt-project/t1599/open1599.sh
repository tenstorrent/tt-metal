#!/bin/bash
# t1599, blx04 side: the wait for sulphur's word that f302 is free, and the step that opens the lane then.
# Sulphur keeps f302 for its rollout (its task 9942), its stream proof (9941) and its Flash proof (9870) and asked for no
# FastH3 job before its note that f302 is free (its notes 89873ce2fd76d25b and d5b42ce215252d3b). Until then the lane is
# shut on the box by its HOLD file and has no READY (READY.held is the finished text of 03:51 EST 12-09).
#   open1599.sh probe      a retry_when: 0 once a note of sulphur newer than the last one read names f302 with a word of
#                          release, or the late time is over (a run then reads the notes and judges); else one line, 1
#   open1599.sh rewait <id of the newest note read> <minutes, 30..180>
#                          not free yet: progress on o634 and o639, a new late time, the waiting hand-off
#   open1599.sh open <id of sulphur's free note>
#                          READY onto the box, HOLD and READY.held aside, the gate read once, the READY note, the receipts
#                          and the done hand-off. Safe to run twice.
# Only a run that has read sulphur's note as saying f302 is free calls open: no text match decides it. No job is sent here.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=om-f3-gbh02; D=/home/smarton/fasth3/data/t1599
TTP=$P/harness/bin/ttp
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
T=$(head -n 1 $P/t1599/LANE)
case $T in /mnt/sulphur/fasth3) ;; *) echo "open1599: LANE is not the lane folder"; exit 2 ;; esac
now() { TZ=America/Toronto date '+%H:%M EST %m-%d'; }
out() { echo "${TTP_RESULT:-${TTP_RUN_DIR:?no TTP_RESULT and no TTP_RUN_DIR}/result.json}"; }
states() {  # sulphur's three tasks, as its own records read now
  local i s o=""
  for i in 9942 9941 9870; do
    s=$(timeout 30 $TTP task sulphur show $i --json 2> /dev/null | python3 -I -c 'import json, sys
try:
    d = json.load(sys.stdin); print((d.get("task") or d).get("status") or "unread")
except Exception:
    print("unread")')
    o="$o${o:+, }$i ${s:-unread}"
  done
  echo "$o"
}
case ${1:?probe, rewait or open} in
probe)
  SEEN=17200; LATE=1796820300  # message 17200: sulphur's note d5b42ce215252d3b; 07:45 EST 12-09
  [ -s $D/open.state ] && read -r SEEN LATE < $D/open.state
  case "$SEEN$LATE" in ''|*[!0-9]*) echo "f302 lane: open.state does not read"; exit 2 ;; esac
  if [ "$(date +%s)" -ge "$LATE" ]; then echo "f302 lane: the late time is over: read sulphur's notes and its tasks"; exit 0; fi
  n=$(timeout 40 $TTP said --notes --days 1 -n 30 --json f302 2> /dev/null | python3 -I -c 'import json, re, sys
try:
    d = json.load(sys.stdin)
    items = d if isinstance(d, list) else d.get("items", d.get("results", []))
    pat = re.compile(r"\bfree[sd]?\b|go ahead|\bopen\b|\bclear\b|released|\bresume|may (submit|send|use)", re.I)
    print(sum(1 for it in items if it.get("sender") == "sulphur" and str(it.get("id", "")).isdigit()
              and int(it["id"]) > int(sys.argv[1]) and pat.search(it.get("text") or "")))
except Exception:
    print(0)' "$SEEN" 2> /dev/null)
  case ${n:-0} in 0|*[!0-9]*) echo "f302 lane: waiting for sulphur's note that f302 is free"; exit 1 ;; esac
  echo "f302 lane: a newer note of sulphur names f302 with a word of release: read it"
  ;;
rewait)
  S=${2:?the id of the newest note of sulphur read}; M=${3:?minutes}
  case "$S$M" in *[!0-9]*) echo "rewait: a message id and minutes"; exit 2 ;; esac
  [ "$M" -ge 30 ] && [ "$M" -le 180 ] || { echo "rewait: 30..180 minutes"; exit 2; }
  R=$(out) || exit 2
  LATE=$(( $(date +%s) + M * 60 ))
  echo "$S $LATE" > $D/open.state.new && mv $D/open.state.new $D/open.state
  ST=$(states)
  EV="f302 lane (task 1599): set up and proven (proof clip bytes equal to blx04 job 366), kept shut by its HOLD file until sulphur's note that f302 is free; sulphur's tasks at $(now): $ST"
  $TTP obligation progress o634 "$EV" | tail -n 1 | cut -c1-160
  $TTP obligation progress o639 "$EV; no Flash job has gone to f302 since the proof clip" | tail -n 1 | cut -c1-160
  python3 -I $P/t1599/result1599.py waiting "$R" "$ST" "$LATE" "$S"
  ;;
open)
  NOTE=${2:?the id of sulphur's note that f302 is free}
  case $NOTE in *[!A-Za-z0-9]*) echo "open: a note id"; exit 2 ;; esac
  R=$(out) || exit 2
  $P/t1599/send1599.sh ready | tail -n 1 | grep '^READY_OK ' || { echo "open: READY was not written"; exit 3; }
  SHA=$($TTP lock $BOX -- $SSH $BOX "cd $T && [ \"\$(cat LANE)\" = $T ] && { [ ! -e HOLD ] || mv -f HOLD HOLD.last; } && { [ ! -e READY.held ] || mv -f READY.held READY.held.last; } && [ ! -e HOLD ] && sha256sum READY | cut -c1-16") || { echo "open: the HOLD file was not moved aside"; exit 4; }
  SHA=$(printf '%s\n' "$SHA" | tail -n 1)
  LINE=$($P/t1599/send1599.sh check 2>&1 | tail -n 1 | cut -c1-200)
  ST=$(states)
  if [ ! -e $D/opened ]; then
    $TTP note "READY: f302 $T/READY bytes equal: yes; opened $(now) after sulphur's note $NOTE; the gate reads now: $LINE" | tail -n 1 | cut -c1-160
    EV="f302 (om-f3-gbh02) is a FastH3 device lane: $T/READY (sha256 $SHA) issued $(now) after sulphur's note $NOTE; proof clip (Flash 10 s first + last, seed 44) bytes equal to blx04 job 366, 15.23 s against 17.186 s; line in harness/bin/fasth3-lanes.txt; one job: tt-project/t1599/send1599.sh submit"
    $TTP obligation receipt o634 "$EV" | tail -n 1 | cut -c1-160
    $TTP obligation receipt o639 "$EV; the lane's job script runs Flash clips" | tail -n 1 | cut -c1-160
    echo "$(now) $NOTE $SHA" > $D/opened
  fi
  python3 -I $P/t1599/result1599.py done "$R" "$ST" "$NOTE" "$LINE" "$SHA"
  ;;
*) echo "probe, rewait or open"; exit 2 ;;
esac
