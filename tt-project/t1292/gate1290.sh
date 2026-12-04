#!/bin/bash
# gate1290.sh: may task #1292 submit a blx04 job now? Read-only, model-free. Exit 0 when both hold, else 1 with the reason.
# Coordinator update of 20:15 PST 12-03: the residency fix (task 1290) has blx04's device before this task. Submit only when
#  (1) task 1290 has a note starting 'S2:' (its reproduction job has ended), or task 1290 is done; and
#  (2) the broker shows no queued or running job of task 1290 (t1290 in the job's full command).
# blx04-submit.sh calls it before every submit; nothing is pulled, cancelled or preempted.
P=/home/smarton/fasth3/tt-metal/tt-project
st=$($P/harness/bin/ttp task --json FastH3 show 1290 2>/dev/null | python3 -I -c 'import json, sys; print(json.load(sys.stdin).get("status", ""))' 2>/dev/null)
s2=
for r in $(ls -d $P/state/runs/[0-9]* 2>/dev/null | awk -F/ '$NF + 0 >= 4684'); do
  [ -f $r/prompt.md ] && [ -f $r/progress.md ] || continue
  grep -q '^# YOUR TASK #1290:' $r/prompt.md 2>/dev/null || continue
  if grep -qE '^[0-9:]+ P[SD]T S2:' $r/progress.md; then s2=$r; break; fi
done
[ -n "$s2" ] || [ "$st" = done ] || { echo "gate1290: task 1290 is '$st' and has no S2: note yet: task 1292 submits nothing"; exit 1; }
q=$(tt-device-mcp status 2>/dev/null) || { echo "gate1290: no broker status"; exit 1; }
for id in $(printf '%s\n' "$q" | awk '/^RUNNING/ { s = 1; next } /^QUEUED/ { s = 2; next } /^RECENT/ { s = 0 } s == 1 && $1 ~ /^[0-9]+$/ { print $1 } s == 2 && $2 ~ /^[0-9]+$/ { print $2 }'); do
  c=$(tt-device-mcp status -j "$id" 2>/dev/null | sed -n 's/^Command: *//p' | head -1)
  [ -n "$c" ] || { echo "gate1290: no command read for broker job $id"; exit 1; }
  case $c in *t1290*) echo "gate1290: broker job $id of task 1290 is queued or running: task 1292 submits nothing"; exit 1 ;; esac
done
[ -n "$s2" ] && s2="in run ${s2##*/}" || s2=none
echo "gate1290: open (task 1290 is '$st', S2 note $s2; no job of task 1290 queued or running)"
exit 0
