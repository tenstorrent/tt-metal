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

## Next step
1. `ttp detach --check tt-project/state/runs/7098/chain1802.rc`; log tail; `data/ref-cells-base/jobs/t1802-1.{log,res,inputs}`.
   A job that ended 7 is sent once more by the chain itself.
2. `ttp lock --cpu yyz2-d30u08 -- bash tt-project/t1802/read1802.sh` -> data/ref-cells-base/out/fwd-lx/read/
   (rows.md, fwd-s4x.jpg, last-s4x.jpg, crops.jpg, noise.json, mp4 pairs).
3. Look at the grids, apply the rule (lifted k of 3 at 8 forwards beside the twin; last-only shows the fault or not).
4. Notes ROWS / PATHS, dated section in private/fl2v-ref/CELLS-base.md, result.json (cells lx-ref-st-4, lx-ref-st-8,
   lx-ref-last-4; no_push).

## Rows on record to set beside (task 1789, luma vs start picture at frames 8/24/120)
- sheet + start, 4 forwards: s42 -17.8/-44.8/-61.5, s43 -17.5/-40.1/-45.6, s44 -12.2/-29.6/-49.9
- plain twin: s42 -1.9/-3.5/-6.9, s43 -2.6/-3.6/-8.0, s44 -1.4/-2.8/-4.6
