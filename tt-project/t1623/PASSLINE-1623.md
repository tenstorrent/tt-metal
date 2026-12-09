# Task 1623: pass line (written 03:25 EST 2026-12-09, before any clip of this task exists; never rewritten)

Question: does fp32 accumulation hold HyperFlow Flash's camera still on the device?

Arms, same start noise per seed (the clip records' noise_sha256 must be equal across arms):
- arm O (flasho10): task 1517's arm O, every accuracy switch on, every speed default off.
- fp32 arm (flashofp10): arm O with fp32 accumulation on every block's attention op (task 1608's arm:
  MINIMAX_H3_SDPA_MM_FIDELITY unset, fp32_dest_acc_en on, HiFi2, chunk pair 128x512).
- step B only if its forward-0 velocity error is at or below 4.13 %: fp32 on the feed-forward matmuls too.

Clips: 10 s (243 frames), 1344x768, first-picture hedgehog ex4, 6 forwards, seeds 42, 43, 45.

Pass line (the spec's): **sign shift at or below the authors' bf16 run's on all three seeds.**

How it is applied (the measure of t1577/PASSLINE.md, unchanged):
- The authors' bf16 run (task 1536, CPU, seed 42, 4 s, 107 frames): sign text 0.05 px, leaves 0.06 px. Their float32 run
  (task 1446, same clip): 0.05 / 0.07 px. Both hold still: under 1 px.
- No authors' bf16 clip exists for seeds 43 and 45, and none at 10 s. This is not known and is said so in the hand-off.
  The line for those seeds is the same as for seed 42: the sign holds, 0 px.
- Measure: t1577/sway.py on the sign crop (x 0..640, y 0..224) against frame 0, every 4th frame. Holds = max shift 0 px
  and largest 4-frame step 0 px. sway.py under-reads the slow drift of seed 43 (task 1577), so each seed is also read
  with the crops/xc measure of task 1577, and a number is quoted only when the difference video under the colour video
  and the crops show the same thing.
- A seed where the fp32 arm's sign shift is 1 px or more by either measure is a slide. Pass = no slide on 3 of 3 seeds.
- Stop rule (the spec's): velocity error above 4.13 % with both steps and a slide on 2 of 3 seeds: stop, no further arm,
  hand off the pairs and the choice for the user as a proposal. Nothing lands from this task either way.

Arm O's earlier clips (task 1577, blx04 job 357): 33, 4, 46 px by crops/xc; 32, 0, 50 px by sway.py. As served: 33, 6, 45 px.
