# Task 1339: fur-window re-judge of task 1315's blur arms against TT Console (reads only)

Run 4842, 06:36 to about 06:55 PST 2026-12-05. No device job, no render, no tree change.

## What was written (all in /home/smarton/fasth3/private/blur-4step/)
- `LINE-0625.txt`: the rule, written 06:37 PST before any read (sha256 103dc906...2575). Not to be rewritten.
- `pffur/`: one perframe.py output per clip at BOX=100,330,320,240 MARGIN=16 (144 clips: task 1315's raw and
  sharpened exports, the chat's clips). Made by `rereadfur.sh` (detached; resumes; log in run 4842).
- `REJUDGE-FUR.txt`: the table (made by `mkrejudgefur.sh`, which only reads and rewrites that one file).
- `crops-fur-s44.jpg`: the seed-44 crop sheet (made by `furcrops.py sheet`).
- `pfchest/`: a chest-only side check (BOX=330,530,90,40), not usable against Console (its subject moves through it).

## Scripts here
- `rereadfur.sh`: reads every clip on the fur window with the chat's tool through fasth3-cpu.
- `furjudge.py table | byframe | seeds`: prints the rows (imports task 1333's rejudge.py for arms, seconds, flicker).
- `furcrops.py sheet | offset`: the crop sheet and the subject's offset in the window; `offsets.txt` is its output.
- `mkrejudgefur.sh`: writes REJUDGE-FUR.txt.

## Result
- Console's row reproduced: 2.39 / 2.45 / 2.31 (frames 8 / 24 / 120). Line 2.09 / 2.15 / 2.01.
- No arm of task 1315 reaches the line on the raw export at any frame. Served: old Eros 1.20 / 1.45 / 1.13, ErosMax
  1.14 / 1.27 / 1.31. Largest lifts: ErosMax two passes 4+3 1.56 / 2.01 / 1.69 (+0.51, 11.06 s, flicker 17.9% lower);
  old Eros +1 forward from 0.444 with higher-fidelity matmuls 1.74 / 1.79 / 1.22 (+0.32, 14.35 s).
- Several arms reach the line only on the sharpened export: not a pass, and in the crop no strand appears.
- The softness is there at frame 0 (ours 0.84 to 1.17 against Console's 1.31) and the gap opens at frames 4 to 8
  (Console 1.47 to 2.39); it does not recover by frame 24 or 120.
- Part of Console's figure is content: mouth wide open with teeth, head up 44 to 52 px; its clip is stretched.
- The chat's clip of our own LightX2V as served reads 2.70 / 2.96 / 3.69, above Console's row: the softness is in
  the Eros and Mystic low-step clips, not in everything the tree renders.
- No clip made with the card's ComfyUI workflow on CPU exists for the hedgehog ex4 picture (4 record searches).
- No person has watched the clips; the crop look is an AI look.

## Not done here
- No closing receipt on o496 (its old Eros part runs in another task); progress recorded at 06:51 PST.
