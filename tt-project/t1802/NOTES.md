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

## Running (hand-off `waiting` at 16:14, run 7098)
- Device job t1802-1 started on the box 16:11:37 (inputs: INPUTS-EQUAL-TO-T1789; box load1 111 at start, another
  task's CPU work). st8 loaded 16:12:22, warm clip 44.6 s, 8 forwards confirmed in the row. One send should hold all arms.
- Detached `read1802b` (run 7098: read1802b.log / read1802b.rc; script after1802.sh): waits for chain1802.rc, then runs
  `ttp lock --cpu yyz2-d30u08 -- bash read1802.sh` (reader output pulled to data/ref-cells-base/out/fwd-lx/read/).
  (`read1802` without the b died at once on a quote in the script: ignore its rc 2.)

## Next step (the wake)
1. `tail -n 30 tt-project/state/runs/7098/chain1802.log | cut -c1-400` (ROW lines, job rc, box hours added by the chain:
   check `fasth3-box-hours` has the 1802 row), `tail -n 40 tt-project/state/runs/7098/read1802b.log` (NOISE, GRID, READ
   lines and the two tables). If the reader failed: fix read1802.py, `ttp lock --cpu yyz2-d30u08 -- bash read1802.sh`.
2. Look at data/ref-cells-base/out/fwd-lx/read/fwd-s4{2,3,4}.jpg (rows tw / st4 / st8, frames 8/24/60/120/180/235),
   last-s4x.jpg (lasttw / last4, frames 0 + six + last), crops.jpg. Apply RULE-forwards.txt: st8 lifted k of 3 (frames
   24 and 120 within 8 levels of the twin AND no dark middle by the look); last4 shows the fault or not per seed;
   reference held k of 3 per arm.
3. `ttp note` ROWS lightx2v refs 4 vs 8 forwards / ROWS lightx2v refs last-only / PATHS lightx2v refs forwards; a dated
   section in /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md (after task 1789's section; head line 'luma lines are
   read on raw clips; the serving host corrects them for users'; fix line updated); copies of fwd-/last- jpgs and mp4s
   to private/fl2v-ref/cells-base/ as fwd-lx-*.
4. result.json: cells lx-ref-st-4 (task 1789's clips, read again), lx-ref-st-8, lx-ref-last-4; no_push; message.

## Rows on record to set beside (task 1789, luma vs start picture at frames 8/24/120)
- sheet + start, 4 forwards: s42 -17.8/-44.8/-61.5, s43 -17.5/-40.1/-45.6, s44 -12.2/-29.6/-49.9
- plain twin: s42 -1.9/-3.5/-6.9, s43 -2.6/-3.6/-8.0, s44 -1.4/-2.8/-4.6
