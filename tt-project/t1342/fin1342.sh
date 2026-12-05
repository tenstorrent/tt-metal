#!/bin/bash
# Task 1342: the model-free end of the card-reference read. Start it detached from the project root:
#   ttp detach fin1342 --idle-ok "waits on the CPU chain refchain1342" -- bash tt-project/t1342/fin1342.sh
# A. now: extras1342.sh on the clips that exist (it waits for the chain's current forward to end), then one CHEST:
#    note with the rows (no reading) and a progress line on order o496. Done once: $P/fin.a holds its exit code.
# B. waits for the rc file of the CPU chain (refchain1342, detached under run 4849).
# C. rc 0: post1342.sh (exports and measures cpu-card with the rest), then extras1342.sh again. Another rc: the last
#    lines of the run's log. One line a stage in $P/fin.status. Exits 0 either way: the next run judges.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1342
P=/home/smarton/fasth3/private/blur-cardref
REF=/home/smarton/fasth3/data/t1342/ref/ex4-s44-f22-card
RC=$ROOT/tt-project/state/runs/4849/refchain1342.rc
TTP=$ROOT/tt-project/harness/bin/ttp
py() { "$ROOT/python_env/bin/python" -I "$@"; }
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" | tee -a "$P/fin.status"; }
if [ ! -s "$P/fin.a" ]; then
    bash "$T/extras1342.sh"; a=$?
    say "A: extras on the clips that exist, rc $a (the count of failed steps)"
    if [ -s "$P/rows-chest.jsonl" ] && [ -s "$P/table-console.txt" ]; then
        "$TTP" note "CHEST: task #1342, rows only, no reading and no crop look yet (whether the chest fur fills the window at each frame is checked when the card clip is read). Chest-fur window BOX=270,520,120,90 MARGIN=16, raw export, seed 44, detail against the start picture at frames 8 / 16 / 21 of the 22-frame clips: $(py "$T/chest1342.py" note "$P/rows-chest.jsonl" | cut -c1-400). $(tr -s ' ' < "$P/table-console.txt" | tr '\n' ';' | cut -c1-700) Files: $P/table-chest.txt, $P/table-console.txt, $P/table-pulse.txt, $P/p2-compare.txt" \
            || say "A: the CHEST note was not sent"
        "$TTP" obligation progress o496 "task 1342: chest-fur rows of the device twins and TT Console in $P/table-chest.txt and $P/table-console.txt; the card clip on CPU is in its full-size forwards" \
            || say "A: the progress line was not recorded"
    fi
    echo "$a" > "$P/fin.a"
fi
while [ ! -s "$RC" ]; do sleep 60; done
rc=$(head -c 8 "$RC" | tr -dc 0-9)
say "B: the CPU chain ended, rc ${rc:-unreadable}"
if [ "$rc" != 0 ]; then
    { echo "last lines of $REF/run.log:"; tail -n 20 "$REF/run.log" | cut -c1-300; } >> "$P/fin.status"
    exit 0
fi
bash "$T/post1342.sh"; say "C: post1342 (cpu-card exported and measured with the rest) rc $?"
bash "$T/extras1342.sh"; say "C: extras with cpu-card rc $? (the count of failed steps)"
exit 0
