# t1802 notes (LightX2V + reference sheet + one anchored picture: 4 against 8 forwards, last-picture-only arm)

Times PST, 2026-12-13.

## Done
- 16:00 rule committed before any clip: RULE-forwards.txt (55cd14ef8392). Never rewrite it.
- Driver, box job script, sender committed (7f2527ce85c0): drive1802.py, job1802.sh, send1802.sh.
- Reader written: read1802.py, read1802.sh (from task 1789's reader).
- Box change entry #10080: folder /mnt/raid/smarton/fasth3-d30u08/t1802 (ends 2026-12-16 16:07).
- Control (arm a, lx-ref-st-4) = task 1789's clips on the box ($T/t1789/out/lx-st/ref), same tree b5fe2096ada7,
  build a29b7b89691c; inputs sha-equal (the sender writes jobs/t1802-1.inputs). Not rendered again.
- 8 forwards = num_inference_steps 9; ref2v v1.0 grid = shift 12 (video) / 3 (audio) over linspace(1, 0, 9):
  expected video 1, 0.98824, 0.97297, 0.95238, 0.92308, 0.87805, 0.8, 0.63158, 0. The driver records the real grid.
- 16:07:39 detached chain `chain1802` (run 7098: chain1802.log / chain1802.rc), arms "st8 last4 lasttw";
  got the box lock at about 16:11 after 3.3 min behind task 1799's CPU hold.

## Finished (run 7102, hand-off `done` at about 16:45)
- Device job t1802-1: 16:11:21 to 16:18:02 on the box, rc 0, 383 s (box-hours row added by the sender), inputs
  INPUTS-EQUAL-TO-T1789, arms st8 / last4 / lasttw each rc 0 (one warm clip, seed 41, then seeds 42-44).
- Reader `read1802b` rc 0 at 16:21:41 (one rsync cut, resumed by `ttp copy`). Noise equal per seed across all arms.
- Rule applied as written (RULE-forwards.txt, not rewritten):
  - 8 forwards lifted 0 of 3. Frames 8/24/120 vs start picture: s42 -17.4/-44.9/-63.3, s43 -15.1/-33.2/-45.7,
    s44 -11.7/-25.2/-50.2; dark from frame 24 to the end by the look on all three; reference held 3 of 3 (4 forwards
    3 of 3 too). Flicker twin / 4 / 8: 1.54/3.22/2.85, 1.72/4.38/4.40, 2.05/3.25/3.00.
  - last picture only shows the fault 3 of 3 by the look (dark at frames 60/120/180, bright at 235 and 242).
    vs own frame 0 at 8/24/120: cell +0.6/-0.7/-24.1, -6.6/-5.4/-7.0, +8.2/-9.3/-34.7; twin +0.4/-2.2/-24.0,
    -21.8/-31.9/-36.1, +0.3/+0.4/-12.9 (frame 0 is the sheet or a collage, so this column does not measure the scene).
    Added reads: mean of frames 60-180 vs the start picture's level, cell / twin -43.6/-8.3, -32.3/-9.4, -44.2/-8.2.
    Last frame vs last picture, cell / twin: -3.2/-1.4, -4.1/-1.3, -3.8/-1.5. Reference held 3 of 3.
- Three notes posted (ROWS 4 vs 8 forwards, ROWS last-only, PATHS). Table section written:
  /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md, '## Added 2026-12-13 16:35 PST (task #1802)', with the fix line
  at the top and task 1789's paragraph stamped; its text is SECTION-cells-base.md here. Copies:
  private/fl2v-ref/cells-base/fwd-lx-* (13 files), RULE-forwards.txt beside the table.
- Fix line: none is known. Ruled out now: more forwards on this recipe; the start anchor or the pair as the trigger.
- Proposed follow-up (not run: the spec orders one job): the sheet with no anchored picture on seeds 42-44, same
  noise, one short job; says whether the dark level is the recipe's own or comes with an anchored picture.
- Left on the box: /mnt/raid/smarton/fasth3-d30u08/t1802 (change entry #10080, ends 2026-12-16 16:07, its undo
  removes the folder by the removal rule). Nothing of this task runs there.

## Rows on record to set beside (task 1789, luma vs start picture at frames 8/24/120)
- sheet + start, 4 forwards: s42 -17.8/-44.8/-61.5, s43 -17.5/-40.1/-45.6, s44 -12.2/-29.6/-49.9
- plain twin: s42 -1.9/-3.5/-6.9, s43 -2.6/-3.6/-8.0, s44 -1.4/-2.8/-4.6
