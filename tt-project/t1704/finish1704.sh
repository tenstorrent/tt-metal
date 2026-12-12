#!/bin/bash
# FastH3 task 1704, the model-free end step (the on_pass_cmd of the wait probe1704.sh).
# It removes task 1495's idle staged folder on yyz2-d30u08 with task 1495's own clean1495.sh (that
# checks Quad's row, that no tray soak and no process of ours runs on the box, removes only
# /mnt/raid/smarton/fasth3-t1495 at nice 19, closes machine change 8178 and tells Quad), under a
# CPU hold of the shared lock yyz2-d30u08 so no device or timing job runs beside it. Then it checks
# that the machine ledger no longer lists 8178 and writes the task's hand-off to $TTP_RESULT.
# A failed ssh is tried once more (the route is cut every few minutes).
# Safe to run twice: clean1495.sh answers "already done" once its marker exists.
# Exit 0: folder removed, change closed, hand-off written.
# Exit 5: Quad's row is not free, nothing was started. 75: the shared lock was not free in a minute,
#         nothing was started.
# Exit 3: the clean-up said not done (its reason is printed). 4: the ledger still lists 8178, or it
#         could not be read. 6: the work is done but there is no usable $TTP_RESULT (run by hand).
set -u
R=/home/smarton/fasth3/tt-metal
TTP=$R/tt-project/harness/bin/ttp
CLEAN=$R/tt-project/t1495/bean/clean1495.sh
B=yyz2-d30u08
CH=8178
DONE=/home/smarton/fasth3/data/t1495/W/clean-$B.done
TSV=/home/smarton/quad/results/yyz2-803/box-status.tsv
L=/home/smarton/fasth3/data/t1704
LOG=$L/finish.log
mkdir -p "$L" || exit 2
cd "$R" || exit 2
stamp() { TZ=America/Toronto date '+%H:%M %Z %m-%d'; }
say() {
  echo "$*"
  echo "$(stamp): $*" >> "$LOG"
}

if [ ! -e "$DONE" ]; then
  row=$(awk -F'\t' -v b="$B" '$1 == b || "yyz2-" $1 == b {print $2 " | " $3 " | " $6}' "$TSV" 2> /dev/null | head -n 1)
  case "$row" in
    free*) ;;
    *)
      say "not done, nothing started: Quad's row for $B is not free ($(printf '%s' "$row" | cut -c1-160)). Change $CH ends 2026-12-17 13:42 EST: within a day of that, extend it or ask Quad when the box is free."
      exit 5
      ;;
  esac
  try=1
  while :; do
    out=$(timeout -k 10 300 "$TTP" lock --cpu --timeout 60 "$B" -- "$CLEAN" W "$B" 2>&1)
    rc=$?
    {
      echo "$(stamp): try $try, rc $rc:"
      printf '%s\n' "$out" | tail -n 25
    } >> "$LOG"
    [ -e "$DONE" ] && break
    if [ "$try" = 1 ] && [ "$SECONDS" -lt 200 ] && printf '%s' "$out" | grep -q "(ssh rc 255)"; then
      try=2
      sleep 20
      continue
    fi
    why=$(printf '%s' "$out" | tail -c 500 | tr '\n' ' ')
    case "$rc" in
      75)
        say "not done, nothing started: the shared lock $B was not free within 60 s: $why"
        exit 75
        ;;
      124 | 137)
        say "not done: the clean-up did not end within 300 s (try $try); the removal may still run on $B. Run this again: $why"
        exit 3
        ;;
      *)
        say "not done (try $try, rc $rc): $why"
        exit 3
        ;;
    esac
  done
fi

list=$("$TTP" machines change list 2>&1)
lrc=$?
n=$(printf '%s\n' "$list" | grep -c '^#[0-9]')
if [ "$lrc" != 0 ] || [ "$n" -lt 1 ]; then
  say "not done: the folder is removed ($DONE) but the machine ledger could not be read (rc $lrc, $n rows): $(printf '%s' "$list" | tail -c 200 | tr '\n' ' ')"
  exit 4
fi
if printf '%s\n' "$list" | grep -q "^#$CH "; then
  say "not done: the folder is removed ($DONE) but the machine ledger still lists change $CH: close it (ttp machines change close $CH --why \"folder removed, see $DONE\")"
  exit 4
fi

when=$(TZ=America/Toronto date -r "$DONE" '+%H:%M %Z %m-%d')
detail=$(head -c 400 "$DONE" | tr '\n' ' ')
say "done: the folder on $B was removed at $when, change $CH is closed ($n open rows in the ledger, none of them $CH)"
if [ ! -e "$L/noted" ]; then
  "$TTP" note "t1704: task 1495's folder on $B was removed at $when, machine change $CH is closed, Quad told" > /dev/null 2>&1 && : > "$L/noted"
fi

case "${TTP_RESULT:-}" in
  "$R"/tt-project/state/runs/*/result.json) ;;
  *)
    say "the work is done, but no hand-off is written: TTP_RESULT is '${TTP_RESULT:-}', not the result.json of a run folder"
    exit 6
    ;;
esac
/usr/bin/python3 - "$when" "$detail" "$DONE" "$LOG" > "$TTP_RESULT.tmp.$$" << 'PY'
import json
import sys

when, detail, done, log = sys.argv[1:5]
t1495 = "[task #1495](https://github.com/tenstorrent/tt-metal/blob/fasth3-opt/tt-project/t1495/NOTES.md)"
t1704 = "[task #1704](https://github.com/tenstorrent/tt-metal/blob/fasth3-opt/tt-project/t1704/NOTES.md)"
message = (
    f"The folder that {t1495} left on yyz2-d30u08 from its first try (/mnt/raid/smarton/fasth3-t1495, 94 G) "
    f"is removed: at {when}, once Quad's row for the box read free and no device job held the box. "
    "Machine change 8178 is closed and Quad is told. Nothing else on the box was touched."
)
summary = (
    f"{t1704}: the idle staged folder of {t1495} on yyz2-d30u08 (/mnt/raid/smarton/fasth3-t1495, 94 G) was removed "
    f"at {when} by tt-project/t1495/bean/clean1495.sh W yyz2-d30u08, run by the task's model-free end step "
    "(tt-project/t1704/finish1704.sh) under a CPU hold of the shared lock yyz2-d30u08, after Quad's row for the box "
    "read free and the box showed no tray soak and no process of ours. `ttp machines change list` no longer lists "
    f"change 8178, and Quad has the note. The clean-up's own record: {detail} "
    "No device job, no render, no sudo; nothing else on the box was touched."
)
json.dump(
    {
        "status": "done",
        "summary": summary,
        "message": message,
        "artifacts": [done, log],
        "metrics": {"machine_change_8178": "closed", "folder_removed_at": when},
        "no_push": "no code: only notes and a clean-up driver under tt-project/t1704",
    },
    sys.stdout,
    indent=1,
)
PY
prc=$?
if [ "$prc" = 0 ] && [ -s "$TTP_RESULT.tmp.$$" ]; then
  mv -f "$TTP_RESULT.tmp.$$" "$TTP_RESULT"
  exit 0
fi
rm -f "$TTP_RESULT.tmp.$$"
say "the work is done, but the hand-off could not be written to $TTP_RESULT (python rc $prc)"
exit 6
