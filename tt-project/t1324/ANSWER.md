Head dip on 10 seeds: final answer (ErosMax v1t, hedgehog ex4, 10 s 1344x768, seeds 42 to 51, blx04 jobs 738, 740, 754 and 795, tree f08d45a1ebf1, rendered 12-05 between 05:30 and 07:56 PST).

**1. Stream pair (first + last picture), per seed 42 to 51. A duck is 3 px or more.**

- Served, one pass 4: head duck 0, 0, 2, 14, 2, 4, 3, 1, 0, 6 px. Ducks on 4 of 10 seeds (45, 47, 48, 51). Pose jump at frames 1-2 on 1 seed (45). 9.97 s a clip.
- 3 small + 1 full, Euler step: 0, 0, 2, 10, 4, 7, 6, 0, 0, 1 px. Ducks on 4 of 10 (45, 46, 47, 48). Pose jump on no seed. 7.10 s a clip.
- 3 small + 1 full, LCM step (task 1316's recipe): 0, 0, 21, 0, 0, 1, 0, 4, 0, 12 px. Ducks on 3 of 10 (44, 49, 51). Pose jump on 1 seed (44). 8.35 s a clip.

The two-pass arm does not duck on more seeds than served: 4 against 4 on the head duck, 0 against 1 on the pose jump.

By my rule the head row of 3 small + 1 full is still a MISS, on head travel: the head moves further than in the served clip on 6 seeds, less on 3 and the same on 1 (median +3.1 px), and task 1316's per-seed reading misses on 4 of the 10 seeds. With the LCM step it is a MISS as well (further on 7 seeds, median +4.8 px). If this cut goes on, it should send the Euler step, not LCM: Euler has no pose jump on 10 seeds and read 1.25 s faster here (the LCM clips ran on a busier host, so that gap may read high).

**2. Small pass against full size (start picture, one pass of 8 forwards), per seed 42 to 51**

- 896x512, Euler: 18, 7, 0, 0, 1, 0, 0, 15, 0, 2 px. Ducks on 3 of 10 (42, 43, 49).
- 1344x768, Euler: 0 px on every seed. Ducks on 0 of 10.
- 896x512, LCM: 0, 14, 12, 2, 4, 0, 6, 0, 0, 9 px. Ducks on 5 of 10 (43, 44, 46, 48, 51).
- 1344x768, LCM: 0, 0, 7, 0, 0, 0, 3, 0, 0, 0 px. Ducks on 2 of 10 (44, 48).

By the rule written before the jobs (3 seeds or more of 10 per step type) the small pass ducks more often: 3 seeds more with Euler, 3 more with LCM, 8 of 20 against 2 of 20 together. So on start-picture clips the dip comes from the small pass, its size or its inputs, and the fix belongs there, not in the refine. The Euler step at full size never ducked.

On streams this does not settle it: the served stream clip has no small pass and still ducks on 4 of 10 seeds. These jobs do not place that cause.

**3. The fix: none is named. A larger small pass is not it.**

- The candidate, a 1120x640 small pass (5/6 size, Euler, the same 10 seeds, job 795): 1, 3, 0, 0, 0, 0, 1, 4, 0, 4 px. Ducks on 3 of 10 (43, 49, 51), the same count as 896x512. My rule names it as the fix only at 3 seeds fewer, so by the rule this is "no finding on 10 seeds".
- What the count hides: its ducks are shallow, 3 to 4 px against 7 to 18 px at 896x512, and it has no pose jump on any seed (896x512 has one, on seed 42). That is an observation, not a pass: the rule was fixed before the clips.
- It also costs too much to serve: 1.128 s a forward against 0.613 s at 896x512. In the stream's 3 + 1 that is about 1.5 s more a clip, about 8.6 s, over the 8.0 s target (an estimate from the forward times, not a measured clip).
- 3/4 size (1008x576), the size first asked for, cannot run: its latent is off the patch grid and the tree falls back to one pass at full size with a log line. 5/6 is the only size of this shape between small and full. By the code a two-pass request at 5/6 runs with the learned upscaler; that was not run on the device.
- What is left is the small pass's input. The card feeds the start picture to its first pass at the final size's crop with no added noise. Our small pass encodes the picture again at the small size and noises it to 0.999. No request key changes that, so it needs a code change behind a switch. That is the next thing to try, handed on as a follow-up code task with one 10-seed job.
- The card's LCM step and sparse small pass are not candidates: LCM ducks on more seeds than Euler at both sizes here.

**4. Seconds per clip on the device (10 clips each, the warm-up clip left out; the parts add up to each total)**

- 3 small + 1 full, Euler: 7.10 s (6.83 to 7.91). That is 0.90 s under the 8.0 s target and 3.40 s over the brief's 3.7 s. Parts: text 0.37, picture 0.36, forwards 3.78, set-up 0.35, upscaler 0.30, sound 0.41, decode 1.44 (0.68 of it on the device), rest 0.08.
- Served, one pass 4: 9.97 s (9.83 to 10.40). Parts: text 0.40, picture 0.17, forwards 7.54, set-up 0.12, sound 0.39, decode 1.29 (0.69 on the device), rest 0.07.
- The saving against served is in the forwards (7.54 s to 3.78 s; a small forward takes 0.633 s, a full one 1.885 s). The second pass gives back 0.30 s for the upscaler, 0.23 s of set-up, 0.19 s of picture encode and 0.15 s of decode.
- 3 small + 1 full, LCM: 8.35 s (7.33 to 10.12), 0.35 s over the target.
- One pass of 8 forwards: 896x512 Euler 7.02 s (0.613 s a forward), LCM 7.76 s (0.71 s); 1120x640 Euler 11.24 s (1.128 s a forward; parts: text 0.05, picture 0.08, forwards 9.02, set-up 0.11, sound 0.40, decode 1.33, rest 0.24; the host was busy during this job, so its decode and rest may read high); 1344x768 Euler 16.74 s (1.837 s), LCM 17.82 s (1.978 s, 9 clips).
- This task measured no further cut toward 3.7 s; the host-side cuts are task 1329's.

**5. Not made**

- The detail, sign-text flicker and background rows of a fix: no arm was named, so by the spec they were not run. The script for them is ready (tt-project/t1324/step4d.py, checked on seed 42).
- No second start picture. 4 of the 5 allowed jobs were used.

**6. Not watched by a person**

No person has watched any clip of this task. There are AI looks only, on sheets of frames 0-11: all 10 seeds of the stream arms, and seeds 42, 43, 44, 48 and 49 of the start-picture arms (the 1120x640 arm on seed 49 only). They show no flash and no broken frame in any arm; in the small-pass clips that duck, the eyes open later and the head sits lower for a few frames. Seeds 45, 46, 47, 50 and 51 of the start-picture arms were not looked at.

Files: /home/smarton/fasth3/private/head-dip-rate/index.html (tables and playable clips, served left and the arm right), pose.html (sheets and looks), table.txt, RULE-RATE.txt, CARD.txt (the card's first pass beside ours).
