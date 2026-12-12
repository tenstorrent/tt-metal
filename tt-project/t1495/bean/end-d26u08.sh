#!/bin/bash
# Task 1495, the end step for yyz2-d26u08 (run 6645): remove our folder there with rm-d26u08.sh (which refuses on a
# tray soak or on a process of ours), then close machine change 8478, tell Quad and write the marker. Model-free and
# safe to run twice: a second run reads the marker and does nothing. Exit 0 done; 255 the route did not answer;
# 3 the box said soak, busy or left (run it again later); 4 the folder is gone but the ledger close failed.
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1495/W
M=$D/clean-yyz2-d26u08.done
TTP=${TTP:-/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp}
[ -e "$M" ] && { echo "already done: $(head -c 300 "$M")"; exit 0; }
out=$(timeout 290 "$ROOT/tt-project/t1495/bean/rm-d26u08.sh" 2>&1); rc=$?
printf '%s\n' "$out" | tail -n 12 | cut -c1-220
[ "$rc" = 0 ] || { [ "$rc" = 255 ] && exit 255; exit 3; }
now=$(TZ=America/Toronto date '+%H:%M %Z %m-%d')
cd "$ROOT" || exit 4
"$TTP" machines change close 8478 --why "task 1495 is finished on yyz2-d26u08: its folder /home/smarton/fasth3-d26u08/cpu1495 was removed at $now (rm-d26u08.sh: STATE gone), nothing of the task runs there" > "$D/clean-yyz2-d26u08.close.log" 2>&1 \
  || { echo "folder gone, but the ledger close failed: $(tail -n 2 "$D/clean-yyz2-d26u08.close.log" | cut -c1-200)"; exit 4; }
"$TTP" note --to Quad "FastH3 task 1495 is finished and off yyz2-d26u08: at $now, with your row for the box free and no tray soak running there, our folder /home/smarton/fasth3-d26u08/cpu1495 was removed (nice 19; nothing else touched) and change entry 8478 is closed. Nothing of task 1495 runs or starts on that box. One idle folder of the task is still on yyz2-d30u08 (/mnt/raid/smarton/fasth3-t1495, 94 G, no process): we leave it untouched while your row for d30u08 reads busy and remove it once it reads free. No answer needed. [Authored by AI]" > "$D/clean-yyz2-d26u08.note.log" 2>&1
printf '%s: /home/smarton/fasth3-d26u08/cpu1495 removed on yyz2-d26u08, change 8478 closed, Quad told (note rc %s). %s\n' "$now" "$?" "$(printf '%s\n' "$out" | grep -m 1 '^STATE')" > "$M"
echo "cleaned.yyz2-d26u08=$now" >> "$D/go.state"
cat "$M"
