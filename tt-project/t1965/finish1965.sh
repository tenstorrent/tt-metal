#!/bin/bash
# Task 1965: the mechanical end of the landing. Gate job a2 (the A/B on the exact land head) against job a1, and
# only on a pass run the land script (ttp push from the land worktree, then the `landed:` note).
#   bash finish1965.sh        log: /home/smarton/fasth3/data/t1965/finish.log
set -u
D=/home/smarton/fasth3/data/t1965
K=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1965/tt-project/t1965
LOG=$D/finish.log
A2=$(ls -d "$D"/out/a2-* 2>/dev/null | sort -V | tail -n 1)
echo "[finish] $(date -u +%FT%TZ) a2 folder: ${A2:-none}" >> "$LOG"
[ -n "$A2" ] && [ -e "$A2/done" ] || { echo "[finish] job a2 has no done file: nothing lands" >> "$LOG"; exit 1; }
python3 "$K/gate1965.py" "$D/out/a1-1" "$A2" >> "$LOG" 2>&1 || { echo "[finish] gate failed: nothing lands" >> "$LOG"; exit 1; }
bash "$K/land1965.sh" >> "$LOG" 2>&1
RC=$?
echo "[finish] land script exit $RC" >> "$LOG"
exit $RC
