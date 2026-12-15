#!/bin/bash
# pass1841.sh (task 1841): the model-free step of the waits on arm A, run by the daemon as on_pass_cmd once
# beat1841.sh passes. For each forward from 4 on that arm A has saved and that has no note yet: the early read
# (early1841.sh), one note with its row, a progress line on o893 and o900. Nothing new saved: only the progress line
# with arm A's live state. Exit 0 then (the daemon moves to the next wait). A non-zero exit wakes the task with the
# lines printed here: arm A's job gone or failed, no answer from the box, the early read failed, or a row that needs
# judging (the authors' likeness at 0.60 or more, more than 0.08 from ours at the same forward, or words wrong), or
# forward 6 saved (exit 10: the final steps), or the clock past the epoch in snd-early/wake-by (exit 11). It must end
# inside the daemon's 600 s for an on_pass_cmd: the early read has 430 s, the same-seconds read 130 s (run 7614: 348 s and 60 s measured, plus a new forward's copy).
# Safe to run twice: a row is noted once (snd-early/pass-<k>.noted). DRY=1 prints the note instead of sending it;
# FROM=<k> starts at forward k (a test).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; ttp=$P/harness/bin/ttp
W=/home/smarton/fasth3/data/flash-voice-authors/snd-early
A=yyz2-d26u08; RA=/home/smarton/fasth3-t1841; AJ=upd1841
now=$(TZ=America/Los_Angeles date +"%H:%M PST %m-%d")
prog() { [ -n "${DRY:-}" ] && { echo "DRY progress: $1"; return; }
  for ob in o893 o900; do $ttp obligation --task 1841 progress $ob "$1" > /dev/null 2>&1 || echo "t1841 pass: no progress line on $ob"; done; touch $W/progress.stamp; }
o=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $A "echo a=\$(grep -c -e '^forward' $RA/rows-voice.txt 2> /dev/null); echo uprc=\$(cat $RA/detach/$AJ.rc 2> /dev/null); kill -0 \$(cat $RA/detach/$AJ.pid 2> /dev/null) 2> /dev/null && echo up=1 || echo up=0; echo last=\$(tail -n 1 $RA/ref-voice-s42/progress.jsonl 2> /dev/null | tr -d '\"{}' | cut -c1-110); echo load=\$(cut -d' ' -f1 /proc/loadavg)" 2> /dev/null) || o=
v() { echo "$o" | sed -n "s/^$1=//p" | head -n 1; }
# No answer (run 7641): the route from the project host to the lab boxes (a loopback forward) or the box itself. A run
# can do nothing then, so before the epoch in snd-early/wake-by this only records progress and exits 0 (the daemon
# moves to the next wait; the probe passes by itself once the box answers and has the row). From LATE on (04:10 PST
# 12-15: the last time the final row could still make o900's 05:00 PST) it also sends the times note, once.
LATE=1797336600
if [ -z "$o" ]; then
  err=$(timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 $A true 2>&1 | tail -n 1 | tr -d '"' | cut -c1-140)
  hard=$(cat $W/wake-by 2> /dev/null); t=$(date +%s)
  if [ "$t" -lt "${hard:-0}" ] 2> /dev/null; then
    prog "$now: no answer from $A (${err:-no ssh message}). Arm A's forward 6 was at block 36 of 50 at 00:39 PST 12-15, unread since; the final row follows 35-45 min after the box answers"
    if [ "$t" -ge $LATE ] && [ ! -e $W/late.noted ]; then
      note="ROWS flash voice authors, times: at $now the project host still cannot reach the lab boxes (the route is down since about 01:00 PST 12-15), so the final row of task #1841 misses 05:00 PST. By its pace the authors' run ended forward 6 on $A about 01:40 PST; that is unread. The forward-6 row, the finished clip's row and the final row follow 35-45 min after the route answers: the wait wakes the task by itself then. Early reads stand as sent: forward 5 authors 0.559 against ours 0.523 at the same forward, line 0.68, one seed."
      if [ -n "${DRY:-}" ]; then echo "DRY note: $note"; else $ttp note "$note" > /dev/null 2>&1 && touch $W/late.noted || echo "t1841 pass: the times note was not sent"; fi
    fi
    echo "t1841 pass: no answer from $A before the wake time: progress recorded"; exit 0
  fi
  echo "t1841 pass: no answer from $A (${err:-no ssh message}) and the wake time in $W/wake-by has come: say what holds and the new time; if the box was restarted, restart arm A from its last saved forward (NOTES.md, the restart rule)"; exit 4
fi
rows=$(v a); rc=$(v uprc)
[ -n "$rc" ] && [ "$rc" != 0 ] && { echo "t1841 pass: the arm A job ended rc=$rc with $rows forwards saved: read its log, restart from the last saved forward"; exit 5; }
[ -z "$rc" ] && [ "$(v up)" = 0 ] && { echo "t1841 pass: the arm A job is gone with no result (a reboot?), $rows forwards saved: restart it with upd26-1841.sh from the last saved forward"; exit 5; }
# forward 6 is the final sound: its row is out, the rest needs the task (exit 10 wakes it)
last6() { [ "${rows:-0}" -ge 6 ] 2> /dev/null && [ -z "${DRY:-}" ] && { echo "t1841 pass: forward 6 is saved and its row is out: the final steps need the task (NOTES.md: judge the row, the final ROWS note, the reply to the serving project, finish1841.sh once the DONE row is there)"; exit 10; }
  [ -s $W/wake-by ] && [ -z "${DRY:-}" ] && [ "$(date +%s)" -ge "$(cat $W/wake-by)" ] 2> /dev/null && { echo "t1841 pass: the wake time in $W/wake-by has come ($rows forwards saved): o900 is due 05:00 PST 12-15, say what is delivered and the new time"; exit 11; }
  return 0; }
new=""; for k in $(seq ${FROM:-4} 6); do [ "$k" -le "${rows:-0}" ] 2> /dev/null && { [ -n "${DRY:-}" ] || [ ! -e $W/pass-$k.noted ]; } && new="$new $k"; done
if [ -z "$new" ]; then
  prog "$now: arm A alive on $A, $rows forwards saved, now at $(v last), host load $(v load)"
  echo "t1841 pass: nothing new saved ($rows forwards): progress recorded"; last6; exit 0
fi
timeout 430 bash $P/t1841/early1841.sh > $W/pass.log 2>&1; erc=$?
[ $erc = 0 ] || { echo "t1841 pass: early1841.sh rc=$erc"; tail -n 6 $W/pass.log | cut -c1-300; exit 6; }
# the same seconds on both tracks (span1841.py): without its rows the note says the windows differ
timeout 130 bash $P/t1841/span1841.sh >> $W/pass.log 2>&1 || echo "t1841 pass: span1841.sh failed: the row is on each track's own window"
judge=0
for k in $new; do
  out=$(python3 -I - $W/measures.jsonl $k $W/span.jsonl << 'PY'
import json, os, sys
def load(p):
    rows = {}
    if os.path.exists(p):
        for l in open(p):
            if l.strip():
                r = json.loads(l); rows[r["name"]] = r
    return rows
rows, span = load(sys.argv[1]), load(sys.argv[3])
k = sys.argv[2]
a, o = rows.get(f"authors-s42-est{k}"), rows.get(f"ours-a2-s42-est{k}")
if not a or not o or a.get("sA") is None:
    sys.exit(3)
sa, so, se = span.get(f"authors-s42-est{k}"), span.get(f"ours-a2-s42-est{k}"), span.get("ours-a2-s42-dec")
if sa and so and se:
    x, y, end = sa["sA_line"], so["sA_line"], se["sA_line"]
    win = "both tracks read on the line's seconds, 5.08-9.96 s"
    more = f" | whole clip: authors {sa['sA_whole']:.3f}, ours {so['sA_whole']:.3f}, ours at the end {se['sA_whole']:.3f}"
else:
    x, y, end = a["sA"], o["sA"], 0.516
    win = f"NOT the same seconds: authors read on {a.get('span')}, ours on {o.get('span')}"
    more = f" | whole clip: authors {a['sA_whole']:.3f}, ours {o['sA_whole']:.3f}"
odd = x >= 0.60 or abs(x - y) > 0.08 or (a.get("wer_line") or 0) > 0.3 or not (sa and so and se)
print("JUDGE" if odd else "OK")
print(f"ROWS flash voice vs authors, early read, forward {k} (the model's clean-sound estimate at that forward, decoded "
      f"with the authors' audio decoder; plain picture + voice route, seed 42; {win}): authors {x:.3f} | ours at the same "
      f"forward {y:.3f} | ours at the end {end:.3f} (served clip 0.518) | line 0.68{more} | authors' words wrong "
      f"{a.get('wer_line')}. On our port the estimate is within 0.01 of the end from forward 4 on. An early read: the "
      f"row of the authors' finished clip follows.")
PY
  ) || { echo "t1841 pass: no row of forward $k in $W/measures.jsonl"; tail -n 4 $W/pass.log | cut -c1-300; exit 7; }
  note=$(echo "$out" | sed -n 2p)
  [ "$(echo "$out" | sed -n 1p)" = JUDGE ] && judge=1
  if [ -n "${DRY:-}" ]; then echo "DRY note: $note"; else $ttp note "$note" || { echo "t1841 pass: the note of forward $k was not sent"; exit 8; }; touch $W/pass-$k.noted; fi
  prog "$now: $(echo "$note" | sed -e 's/ (the model.*9.96 s)//' -e 's/ (the model.*seed 42[^)]*)//' -e 's/ On our port.*//' | cut -c1-300)"
  echo "t1841 pass: forward $k noted: $(echo "$note" | sed -e 's/.*s): authors/authors/' -e 's/.*seed 42): //' | cut -c1-160)"
done
[ $judge = 1 ] && { echo "t1841 pass: a row needs judging (the authors' likeness near the line, far from ours, or words wrong)"; exit 9; }
last6
exit 0
