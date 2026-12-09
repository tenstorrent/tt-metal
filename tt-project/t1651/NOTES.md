# Task #1651: record fix of task 1640's Flash low-res tables (2026-12-09 EST)

Steps cause: task 1640's 10 s rows job (tx10v) ended rc 1. `steps1429.py` raised `ValueError: cannot reshape array of size 49120
into shape (2,324000)` while loading the audio file (`<clip>.aud.npy`) of arm clip t1631tx10-lr23v-mos-n243-f6-t-s42 (base's s42
steps passed, so the bad file is the arm's). Logged at 13:01:11 UTC (first run) and 13:11:45 UTC (second run); /home/smarton/fasth3/data/t1640/rows/tx10v/log/qual.log lines 26, 61.
Lines lacking seed 42 because of it: 'first pass: PCC frames (steps1429)' and 'first pass: audio cosine'. Both post, decide nothing.

Changed files (all outside git, under /home/smarton/fasth3/private/flash-cuts/):
- lowres-text-headdip/lr23v/QUAL-per-seed-task1640.txt (new; first line is the NOTE) + lr23v/bgviz/ (copy of tx10v/bgviz)
- lowres-text-headdip/TABLE.txt (one pointer line appended)
- lowres-1640/TABLE.txt (CORRECTION line inserted after the lr23o frame-120 line)
- lowres-1640/lr23o/bgviz/ and lowres-1640/lr23f/bgviz/ (plain copies from data/t1640/rows/*/bgviz)

Correction: lr23o seed 42 frame 120, arm: old -3.0, new +3.0 (lr23o/dark/t1640tx15-lr23o-mos-n362-f6-t-s42-raw.txt: f0 89.7, f120 92.7).
All other lr23o and lr23f luma cells (frames 8, 24, 120; seeds 44 42 43 45 46; arm/base) match their raw files. MISS 4 of 5 stands.

For a later copy of after1640.sh (task 1640's script, not edited here):
- end rc 1 (and say so in its notes) when the 10 s table is not redone: it skipped the copy of the failed table and still ended rc 0.
- luma1640.py's output is scaled by 255/219 while the rule script reads unscaled Y (as stated in the task spec; not re-checked here).
