# Task 1333: task 1315's blur arms re-judged on the blur line of 05:40 PST 12-05

Run 4832, started 05:59 PST 2026-12-05. Reads and notes only: no device job, no tree change, nothing pushed.

## What was asked

Order o496 (message id 3142, chat c3897f6). The blur line changed at 05:40 PST 12-05 (message id 3201, set by the
chat agent about 05:25 PST, adopted by the coordinator): TT Console LightX2V's own row with a 16-pixel border left
out, 1.25 / 1.37 / 1.27 at frames 8 / 24 / 120; an arm passes at 1.20 / 1.32 / 1.22 or above at every frame, inside
8.0 s on the device (denoise + decode), with no more flicker than the served arm (a change counts from 3%).
Old Eros first. The export sharpen is a measure, never the fix (message id 3155).

## What was done

1. Step 1 (commit `tt-project/t1315/table1315.py`): nothing to commit, it was already in e80d380ae803.
2. `TABLE-BLUR.txt`'s rows are whole frame for every arm but q7ah. So every clip of task 1315 (raw exports,
   sharpened exports, the chat's clips, Console's clips; 132 files) was read again with the chat's tool
   `/home/smarton/chat-run/perframe.py` at MARGIN=16 (`python3 -I`, read-only, through `harness/bin/fasth3-cpu`):
   `reread16.sh`, detached as `reread1333`, rows in `/home/smarton/fasth3/private/blur-4step/pf16/`.
   The tool's file changed at 05:58 PST (sha256 21c036a2dd36...; the table cites 918e87ffbc6d... of 05:09 PST);
   the q7ah rows read the same with both.
3. `margin_check.py`: our cropped exports read the same with and without the margin (96 clips: mean difference
   0.002, largest 0.01); Console's stretched clip is the one that changes (1.37 / 1.48 / 1.41 whole frame,
   1.25 / 1.37 / 1.27 with the margin). Flicker reads about 6% higher (4.4 to 7.1%) with the margin for every clip.
   The table set q7ah's margin flicker against q7a's whole-frame flicker; on equal footing q7ah served is 3.5%
   under q7a served (the table implied 2% over), q7ah p30 +0.5%, q7ah 8 Euler +12.3%.
4. `rejudge.py` (subcommands `rejudge`, `vbench`, `q7ah`) and `mkrejudge.sh` write
   `/home/smarton/fasth3/private/blur-4step/REJUDGE.txt`: Console both ways, each arm's three-seed mean at frames
   0 / 8 / 24 / 120 with pass or miss per frame, flicker against the served arm in the same export, denoise + decode
   seconds, the sharpened rows as a measure, the VBench means, the q7ah rows beside the lossless read, and the 8
   lines on why old Eros ends soft (`why-olderos.txt`).
5. One dated line appended to `/home/smarton/fasth3/private/blur-4step/RULE-BLUR.txt` at 06:15 PST (the first
   3851 bytes unchanged, sha256 abbe63b897c7f6c0... before and after).
6. Note `REJUDGE:` posted at 06:13 PST (`note-rejudge.txt`), old Eros rows first.

## Result

- No arm of task 1315 passes the new line on the raw export, and none is inside 8.0 s.
- Old Eros: served 0.90 / 0.95 / 0.83 at 8.83 s; best arm is p30 with higher-fidelity matmuls, 1.13 / 1.16 / 1.02
  at 14.35 s (0.07 to 0.20 under the line); best return is p31, 1.02 / 1.08 / 0.92 at 10.98 s with 5% less flicker.
- ErosMax: served 0.85 / 0.83 / 0.82 at 9.02 s; closest is two passes 4 small + 3 full, 1.10 / 1.19 / 1.20 at
  11.06 s with 18% less flicker (0.02 to 0.13 under the line).
- The sharpened exports clear the detail numbers (old Eros served 1.44 / 1.51 / 1.31) and raise flicker by about
  8%: a measure only.
- VBench (48 clips): background consistency falls by about 0.002, more than the served arm's seed spread, in
  ErosMax two passes 4+3, ErosMax r347 and old Eros p31, and subject consistency in ErosMax two passes; imaging
  quality moves with the detail rows but inside the seed spread. The q7ah clips have no VBench rows.
- No person has watched these clips.

## To run again

```
tt-project/t1333/reread16.sh          # resumes: skips rows already in pf16/
tt-project/t1333/mkrejudge.sh         # rewrites REJUDGE.txt
tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1333/margin_check.py
```

## Not done here

No closing receipt on o496 (its old Eros part still runs in another task). No VBench for q7ah. No device job.
