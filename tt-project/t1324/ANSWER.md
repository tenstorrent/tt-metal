Head dip on 10 seeds: the answer so far (ErosMax v1t, hedgehog ex4, 10 s 1344x768, seeds 42 to 51, blx04 jobs 738, 740 and 754, tree f08d45a1ebf1). One arm, the fix candidate, has not run yet: its submit waits on the disk check (section 5).

**1. Stream pair (first + last picture), per seed 42 to 51. A duck is 3 px or more.**

- Served, one pass 4: head duck 0, 0, 2, 14, 2, 4, 3, 1, 0, 6 px. Ducks on 4 of 10 seeds (45, 47, 48, 51). Pose jump at frames 1-2 on 1 seed (45). 9.97 s a clip.
- 3 small + 1 full, Euler step: 0, 0, 2, 10, 4, 7, 6, 0, 0, 1 px. Ducks on 4 of 10 (45, 46, 47, 48). Pose jump on no seed. 7.10 s a clip.
- 3 small + 1 full, LCM step (task 1316's recipe): 0, 0, 21, 0, 0, 1, 0, 4, 0, 12 px. Ducks on 3 of 10 (44, 49, 51). Pose jump on 1 seed (44). 8.35 s a clip.

The two-pass arm does not duck on more seeds than served: 4 against 4 on the head duck, 0 against 1 on the pose jump.

By my rule the head row of 3 small + 1 full is still a MISS, on head travel: the head moves further than in the served clip on 6 seeds, less on 3 and the same on 1 (median +3.1 px), and task 1316's per-seed reading misses on 4 of the 10 seeds. With the LCM step it is a MISS as well (further on 7 seeds, median +4.8 px).

**2. Small pass against full size (start picture, one pass of 8 forwards), per seed 42 to 51**

- 896x512, Euler: 18, 7, 0, 0, 1, 0, 0, 15, 0, 2 px. Ducks on 3 of 10 (42, 43, 49).
- 1344x768, Euler: 0 px on every seed. Ducks on 0 of 10.
- 896x512, LCM: 0, 14, 12, 2, 4, 0, 6, 0, 0, 9 px. Ducks on 5 of 10 (43, 44, 46, 48, 51).
- 1344x768, LCM: 0, 0, 7, 0, 0, 0, 3, 0, 0, 0 px. Ducks on 2 of 10 (44, 48).

By the rule written before the jobs (3 seeds or more of 10 per step type) the small pass ducks more often: 3 seeds more with Euler, 3 more with LCM, 8 of 20 against 2 of 20 together. So on start-picture clips the dip comes from the small pass, its size or its inputs, and the fix belongs there, not in the refine. The Euler step at full size never ducked.

On streams this does not settle it: the served stream clip has no small pass and still ducks on 4 of 10 seeds. These jobs do not place that cause.

**3. The fix**

No fix is named yet.

- Size: the candidate arm is a 1120x640 small pass (Euler, the same 10 seeds, one job). It is named as the fix only if it ducks on 0 of 10 seeds. It has not run (section 5). By the code a two-pass request at that size runs with the learned upscaler (its 40x70 latent is on the patch grid); that is read from the code, not run on the device.
- Input: the card feeds the start picture to its first pass at the final size's crop with no added noise. Our small pass encodes the picture again at the small size and noises it to 0.999. No request key changes that, so it needs a code change; it is the first input to try, and I handed it on as a follow-up code task.
- The card runs the LCM step in both passes and a sparse small pass. Neither is a candidate: LCM ducks on more seeds than Euler at both sizes here.

**4. Seconds per clip on the device (10 clips each, the warm-up clip left out; the parts add up to each total)**

- 3 small + 1 full, Euler: 7.10 s (6.83 to 7.91). That is 0.90 s under the 8.0 s target and 3.40 s over the brief's 3.7 s. Parts: text 0.37, picture 0.36, forwards 3.78, set-up 0.35, upscaler 0.30, sound 0.41, decode 1.44 (0.68 of it on the device), rest 0.08.
- Served, one pass 4: 9.97 s (9.83 to 10.40). Parts: text 0.40, picture 0.17, forwards 7.54, set-up 0.12, sound 0.39, decode 1.29 (0.69 on the device), rest 0.07.
- The saving against served is in the forwards (7.54 s to 3.78 s; a small forward takes 0.633 s, a full one 1.885 s). The second pass gives back 0.30 s for the upscaler, 0.23 s of set-up, 0.19 s of picture encode and 0.15 s of decode.
- 3 small + 1 full, LCM: 8.35 s (7.33 to 10.12), 0.35 s over the target.
- One pass of 8 forwards: 896x512 Euler 7.02 s (0.613 s a forward), LCM 7.76 s (0.71 s); 1344x768 Euler 16.74 s (1.837 s), LCM 17.82 s (1.978 s, 9 clips).
- This task measured no further cut toward 3.7 s; the host-side cuts are task 1329's.

**5. What waits**

The candidate job was ready at 07:25 PST. Since then the harness's disk check refuses every FastH3 submit: /home/smarton/fasth3/data held 1304 G at 07:25 PST and 1337 G at 07:41 PST against the 1300 G limit. This task's own folder holds 14 G and the job adds about 0.5 G. By the order to use that check as the limit and not to free room first, I free nothing and wait on the check. No clean-up task was running at 07:45 PST, so I asked the coordinator for one. The job goes in by itself when the check passes, and its rows and pages are then made without a model run. After that I report its rate, its seconds and, if it is named, the detail, flicker and background rows. If no submit is possible by 13:36 PST I stop waiting and say so.

**6. Not watched by a person**

No person has watched any clip of this task. There are AI looks only, on sheets of frames 0-11: all 10 seeds of the served stream arm, and seeds 42, 43, 44, 48 and 49 of the start-picture arms. They show no flash and no broken frame in any arm; in the small-pass clips that duck, the eyes open later and the head sits lower for a few frames. Seeds 45, 46, 47, 50 and 51 of the start-picture arms were not looked at.

Files: /home/smarton/fasth3/private/head-dip-rate/index.html (tables), pose.html (sheets and looks), table.txt, RULE-RATE.txt, CARD.txt (the card's first pass beside ours).
