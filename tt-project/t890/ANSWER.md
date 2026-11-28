Mask pass at 10 s: 2.34 ms a call against "0 ms saved" (your message 1221). Interim answer, 20:55 PST 11-27: the timing is settled; the held-mask quality verdict waits for the dense VBench scores.

Answer: removing the Sol pre-pass saves 17 ms a step at 10 s, not 0. The pre-pass costs device work (23-29 ms a step), not host time. The 2.34 ms a call is real, but it is planning inside the sparse op, and reusing the mask does not remove it: no mask-reuse test so far skips any of it.

New A/B on blx04 (jobs 919 and 929, ended 19:10 PST): 10Eros-Max, 10 s, 1344x768, 8 forwards, Sol card13, same seeds, arms as blocks, first clip dropped, 3 timed clips an arm.

Arm: ms a step (min-max), whole clip
- Sol: 1383.6 (1380-1397), 14.01 s
- held (pre-pass skipped on forwards 2-8): 1366.5 (1365-1369), 14.61 s
- host delay (0.6 ms busy-wait before each sparse call, no device work): 1383.5 (1380-1399), 15.24 s
- pre-pass run twice: 1412.8 (1409-1426), 14.23 s
- held, pre-pass still run and its result thrown away: 1389.8 (1388-1395), 13.15 s
- only the mask held (built-in reuse; 3 saved clips, not a timed block): about 1386
- dense (2 clips): 1884.2, 17.76 s

What it shows:
- Host time is free. The pure host delay costs 0 ms a step (-0.1, same video as Sol): the step is device-bound.
- A second pre-pass costs +29 ms a step, so #773's +30 holds. The cost is the pre-pass's device ops (pool, 2 gathers, route) queued on the device: running it and throwing the result away costs 23 ms a step.
- Removing it saves 17 ms a step (15, 22 and 18 by seed), 0.12 s a clip. #773's 0 ms does not reproduce. It had 2 clips an arm on another prompt; its data cannot say why it read 0. The 17 is 23 minus 6: the sparse calls run about 6 ms a step slower on a held mask.
- Holding only the mask saves nothing today (+2 ms): the op still plans on every call.
- Whole clip = 8 x step + stages, residue 0.002-0.02 s. Sol: 11.07 + encoder 0.21 + audio 0.06 + set-up 0.14 + decode 2.48 + other 0.04 = 14.00 of 14.01. The clip totals differ by the decode's host-side joining (0.3-2.4 s with box load), not by the arms.

Profile numbers beside the A/B:
- Mask pass inside the sparse op, 2.34 ms a call (#840) = 117 ms a step, and the part of it #891 found skippable on a held mask, at most 1.10 ms a call (0.385 s a clip, estimated net 0.26 s): held and mask-held skip none of it, so the 17 ms and the +2 ms do not test it. Only a plan cache inside the op does (#901, queued, not measured yet).
- Pre-pass between device syncs: 2.27 ms a call = 113 ms a step, against 17-29 ms in the A/B. The syncs are the difference: the synced runs are 222 ms a step slower (Sol) and 103 ms (held). The A/B numbers are the real cost.

Plan cache inside the op (a proposal, your call): held pre-pass 0.12 s a clip (measured) + skipped planning 0.26 s (estimated by #891, ceiling 0.385 s) = about 0.38 s a clip, ceiling 0.50 s, 3% of the 14.0 s clip. It is real but small, and it only pays if held masks keep quality. I propose to keep it, behind the larger cuts.

Held-mask quality so far (4 clips: 3 seeds of one prompt and a speech clip):
- Look: no seams, blocks or smears in held or mask-held; they look like Sol. Sheet: /home/smarton/fasth3/private/held-masks-sheet/index.html
- VBench, held against Sol: subject +0.0006, background -0.0025, imaging -0.0016, all inside Sol's own clip-to-clip spread; motion smoothness -0.0008, below Sol on 4 of 4 clips (Sol's spread is 0.0006). The speech clip is the worst (background -0.023, imaging -0.022). Mask-held (2 clips) is below Sol on no dimension.
- Audio as served: no clipping; the speech clip is as loud as Sol's and every script word is heard in all four arms; the quiet ambience clips are 0.7-2.5 LU quieter than Sol's (Sol's are 1.3-2.9 LU quieter than dense).
- First pass only: held against dense PSNR 13.1 dB, PCC 0.65 (Sol against dense 13.7 dB, 0.66); the arms make different videos.
- Not in yet: dense VBench and dynamic_degree. Scoring is queued behind other lists on blx04 and exabox; I expect them between 22:30 and 23:30 PST and send the verdict then.

Against the target: Sol 14.0 s here (13.15 s in the gap table) against NVIDIA's 3.73 s. Open cuts per 10 s clip: 4 forwards 5.72 s, low-res first steps 1.4-3.0 s, 10% kept 1.0 s, A + A2 0.64 s, plan cache up to 0.50 s, to_out rows 0.24 s. Table: /home/smarton/fasth3/private/gap-table/index.html
