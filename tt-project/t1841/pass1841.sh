#!/bin/bash
# pass1841.sh (task 1841): the model-free step of the waits on arm A, run by the daemon as on_pass_cmd once
# beat1841.sh passes. For each forward from 4 on that arm A has saved and that has no note yet: the early read
# (early1841.sh), one note with its row, a progress line on o893 and o900. Nothing new saved: only the progress line
# with arm A's live state. Exit 0 then (the daemon moves to the next wait). A non-zero exit wakes the task with the
# lines printed here: arm A's job gone or failed, no answer from the box, the early read failed, or a row that needs
# judging (the authors' likeness at 0.60 or more, more than 0.08 from ours at the same forward, or words wrong).
# Safe to run twice: a row is noted once (snd-early/pass-<k>.noted). DRY=1 prints the note instead of sending it;
# FROM=<k> starts at forward k (a test).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; ttp=$P/harness/bin/ttp
W=/home/smarton/fasth3/data/flash-voice-authors/snd-early
A=yyz2-d26u08; RA=/home/smarton/fasth3-t1841; AJ=upd1841
o=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $A "echo a=\$(grep -c -e '^forward' $RA/rows-voice.txt 2> /dev/null); echo uprc=\$(cat $RA/detach/$AJ.rc 2> /dev/null); kill -0 \$(cat $RA/detach/$AJ.pid 2> /dev/null) 2> /dev/null && echo up=1 || echo up=0; echo last=\$(tail -n 1 $RA/ref-voice-s42/progress.jsonl 2> /dev/null | tr -d '\"{}' | cut -c1-110); echo load=\$(cut -d' ' -f1 /proc/loadavg)" 2> /dev/null) || o=
v() { echo "$o" | sed -n "s/^$1=//p" | head -n 1; }
[ -n "$o" ] || { echo "t1841 pass: no answer from $A. If the host is down or was restarted: restart arm A from its last saved forward (NOTES.md, the restart rule)"; exit 4; }
rows=$(v a); rc=$(v uprc)
[ -n "$rc" ] && [ "$rc" != 0 ] && { echo "t1841 pass: the arm A job ended rc=$rc with $rows forwards saved: read its log, restart from the last saved forward"; exit 5; }
[ -z "$rc" ] && [ "$(v up)" = 0 ] && { echo "t1841 pass: the arm A job is gone with no result (a reboot?), $rows forwards saved: restart it with upd26-1841.sh from the last saved forward"; exit 5; }
now=$(TZ=America/Los_Angeles date +"%H:%M PST %m-%d")
prog() { [ -n "${DRY:-}" ] && { echo "DRY progress: $1"; return; }
  for ob in o893 o900; do $ttp obligation progress --task 1841 $ob "$1" > /dev/null 2>&1 || echo "t1841 pass: no progress line on $ob"; done; }
new=""; for k in $(seq ${FROM:-4} 6); do [ "$k" -le "${rows:-0}" ] 2> /dev/null && [ ! -e $W/pass-$k.noted ] && new="$new $k"; done
if [ -z "$new" ]; then
  prog "$now: arm A alive on $A, $rows forwards saved, now at $(v last), host load $(v load)"
  echo "t1841 pass: nothing new saved ($rows forwards): progress recorded"; exit 0
fi
timeout 520 bash $P/t1841/early1841.sh > $W/pass.log 2>&1; erc=$?
[ $erc = 0 ] || { echo "t1841 pass: early1841.sh rc=$erc"; tail -n 6 $W/pass.log | cut -c1-300; exit 6; }
judge=0
for k in $new; do
  out=$(python3 -I - $W/measures.jsonl $k << 'PY'
import json, sys
rows = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    rows[r["name"]] = r
k = sys.argv[2]
a, o = rows.get(f"authors-s42-est{k}"), rows.get(f"ours-a2-s42-est{k}")
if not a or not o or a.get("sA") is None:
    sys.exit(3)
odd = a["sA"] >= 0.60 or abs(a["sA"] - o["sA"]) > 0.08 or (a.get("wer_line") or 0) > 0.3
print("JUDGE" if odd else "OK")
print(f"ROWS flash voice vs authors, early read, forward {k} (the model's clean-sound estimate at that forward, decoded "
      f"with the authors' audio decoder; plain picture + voice route, seed 42): authors {a['sA']:.3f} | ours at the same "
      f"forward {o['sA']:.3f} | ours at the end 0.516 (served clip 0.518) | line 0.68 | authors' words wrong "
      f"{a.get('wer_line')}. On our port the estimate is within 0.01 of the end from forward 4 on. An early read: the "
      f"row of the authors' finished clip follows.")
PY
  ) || { echo "t1841 pass: no row of forward $k in $W/measures.jsonl"; tail -n 4 $W/pass.log | cut -c1-300; exit 7; }
  note=$(echo "$out" | sed -n 2p)
  [ "$(echo "$out" | sed -n 1p)" = JUDGE ] && judge=1
  if [ -n "${DRY:-}" ]; then echo "DRY note: $note"; else $ttp note "$note" || { echo "t1841 pass: the note of forward $k was not sent"; exit 8; }; touch $W/pass-$k.noted; fi
  prog "$now: $(echo "$note" | sed -e 's/ (the model.*seed 42)//' -e 's/ On our port.*//' | cut -c1-300)"
  echo "t1841 pass: forward $k noted: $(echo "$note" | sed -e 's/.*seed 42): //' | cut -c1-160)"
done
[ $judge = 1 ] && { echo "t1841 pass: a row needs judging (the authors' likeness near the line, far from ours, or words wrong)"; exit 9; }
exit 0
