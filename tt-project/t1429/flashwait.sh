#!/bin/bash
# flashwait.sh gate|waits|rows: a read-only read of the blx04 broker's job rows for the HyperFlow Flash tasks' jobs
# (tasks #1444, #1445, #1446; their labels start with `flash`). Coordinator's update of 09:40 PST 12-07 to task #1429:
# "Resubmit the withdrawn jobs unchanged once the broker's job rows show that a `flash` job has started or ended and
# no `flash` job waits, or at 11:30 PST if no `flash` job has shown by then. From then on: at most one job of yours
# in line, none while a `flash` job waits".
#   gate : exit 0 when no flash job waits and (one has started or ended, or it is 11:30 PST 12-07 or later); else one
#          fixed line and exit 1. blx04-submit.sh calls it before every submit.
#   waits: exit 0 while a flash job waits in line, 1 when none does, 2 when the broker did not answer.
#   rows : the flash jobs seen: id, status, command.
# A job counts as a Flash job by its full command (`tt-device-mcp status -j <id>`; the rows cut commands short): a
# word that starts with `flash`, or a path of tasks 1444-1446. Rows of task 1429 and ids up to MIN are skipped.
MODE=${1:-gate}; T0=${T1429_FLASH_T0:-1796671800}; MIN=${T1429_FLASH_MIN:-595}
NOTYET="flashwait: not yet (a flash job waits on blx04, or none has shown and it is before 11:30 PST)"
out=$(timeout 20 tt-device-mcp status 60 2>/dev/null) || out=
answered=0; printf '%s\n' "$out" | grep -q '^RECENT' && answered=1
ids=$(printf '%s\n' "$out" | awk -v min="$MIN" '
  /^RUNNING/ { s = "r"; next } /^QUEUED/ { s = "q"; next } /^RECENT/ { s = "c"; next }
  /\/t1429\// { next }
  { id = "" }
  s == "r" && $1 ~ /^[0-9]+$/ { id = $1 }
  s == "q" && $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ { id = $2 }
  s == "c" && $1 ~ /^[0-9][0-9]$/ && $2 ~ /^[0-9][0-9]:[0-9][0-9]:[0-9][0-9]$/ && $3 ~ /^[0-9]+$/ { id = $3 }
  id != "" && id + 0 > min + 0 { print id }' | sort -un)
waits=0; shown=0
for id in $ids; do
  j=$(timeout 10 tt-device-mcp status -j "$id" 2>/dev/null) || continue
  cmd=$(printf '%s\n' "$j" | sed -n 's/^Command: *//p' | head -1)
  st=$(printf '%s\n' "$j" | awk '/^Status:/ { print $2; exit }')
  printf '%s\n' "$cmd" | sed 's/tt-flash//g' | grep -qiE '(^|[^a-z])flash|/t144[456]/|run144[456]' || continue
  [ "$MODE" != rows ] || printf '%s\t%s\t%s\n' "$id" "$st" "$cmd"
  case $st in
    queued) waits=1 ;;
    killed) printf '%s\n' "$j" | grep -q 'CANCELLED before it started' || shown=1 ;;
    "") ;;
    *) shown=1 ;;
  esac
done
case $MODE in
  rows) echo "flashwait: broker answered $answered, flash job waits $waits, flash job started or ended $shown, ids read: $(echo $ids | wc -w)"; exit 0 ;;
  waits) [ $answered = 1 ] || exit 2
         [ $waits = 1 ]; exit ;;
  *) if [ $answered = 1 ] && [ $waits = 0 ] && { [ $shown = 1 ] || [ "$(date +%s)" -ge "$T0" ]; }; then echo "flashwait: open"; exit 0; fi
     echo "$NOTYET"; exit 1 ;;
esac
