# t932: the final chat answer, written in run 3579 for the wake after land932 ends
Fill <...> from /home/smarton/fasth3/data/t932/land932.out (the MEAN line: imaging, subject, background, off -> default;
the LANDED sha; the landing time in PST from the '[land932] ... LANDED' line, which is in UTC: PST = UTC - 8 h).
Use the PASS text when land932.out has 'LANDED', the FAIL text when it has 'FAILED'. No AI tag: it is the user's own chat.

## PASS
Step cache on 10Eros-Max Non-Turbo: 10 s text jobs now reuse steps by default too. It landed on ltx-rt at <HH:MM> PST (<sha11>). Three of the four cells are on by default; 10 s image jobs stay on full steps. Sulphur has the commits, clip times and the off switch; each is live once sulphur deploys it.

| cell | full steps: step, clip | default: computed step, reused step, clip | reused steps | verdict |
|---|---|---|---|---|
| 6 s text | 0.97 s, 48.5 s | 0.97 s, 0.03 s, 27.4 s | 22-23 of 49 | holds, on by default (d67148c1091) |
| 6 s image | 1.07 s, 53.7 s | 1.07 s, 0.04 s, 30.3 s | 23 of 49 | holds, on by default (cc5324750d4) |
| 10 s text | 1.73 s, 86.5 s | 1.73 s, 0.05 s, 51.3 s | 21 of 49 | holds, on by default (<sha11>) |
| 10 s image | 1.92 s, 96.1 s | 1.92 s, 0.05 s, 43.9 s | 28 of 49 | fails: 2 of 5 clips softer, stays on full steps |

The first three rows are pan and tracking prompts. With a still camera more steps are reused: 6 s text 25.2 s, 6 s image 25.0 s, 10 s text 46.3 s. The 10 s image row is still-camera prompts.

10 s text check: 5 pan and tracking clips. The background is as steady as with full steps (ratio 0.92, worst pair 1.03). The side-by-side look shows no doubled or ghosted figures; the pan frames of one clip are slightly softer (sharpness 0.995 of full steps). VBench on those clips: imaging <a> -> <b>, subject <a> -> <b>, background <a> -> <b>, level by the rule set before scoring. Sheets: /home/smarton/fasth3/private/t932-stepcache-nt/cam-text10. All verdicts: /home/smarton/fasth3/private/t932-stepcache-nt/VERDICT.txt.

Where the 10 s text clip's time goes: 28 computed steps x 1.73 s + 21 reused x 0.05 s = 49.4 s of 49.65 s denoising, plus 1.56 s for the other stages = 51.2 s against 51.28 s measured.

Gap: the 3.7 s target is the 10 s Turbo clip. Non-Turbo is the 50-step 'Full steps' choice and is not on that row, so the gap table is unchanged (/home/smarton/fasth3/private/gap-table/index.html). No open cut is left in this task: 10 s image would be 96.1 -> 43.9 s but fails the look.

Off switch: MINIMAX_H3_STEP_CACHE=0.

## FAIL
Step cache on 10Eros-Max Non-Turbo: 10 s text jobs stay on full steps. On pan and tracking clips VBench imaging drops from <a> to <b> (<delta>, <n> of 5 clips lower), past the bound set before scoring. Nothing landed for this cell. The 6 s cells are on by default; both 10 s cells stay on full steps.

| cell | full steps: step, clip | default or cache: computed step, reused step, clip | reused steps | verdict |
|---|---|---|---|---|
| 6 s text | 0.97 s, 48.5 s | 0.97 s, 0.03 s, 27.4 s | 22-23 of 49 | holds, on by default (d67148c1091) |
| 6 s image | 1.07 s, 53.7 s | 1.07 s, 0.04 s, 30.3 s | 23 of 49 | holds, on by default (cc5324750d4) |
| 10 s text | 1.73 s, 86.5 s | 1.73 s, 0.05 s, 51.3 s | 21 of 49 | fails: softer on camera-motion clips, stays on full steps |
| 10 s image | 1.92 s, 96.1 s | 1.92 s, 0.05 s, 43.9 s | 28 of 49 | fails: 2 of 5 clips softer, stays on full steps |

The first three rows are pan and tracking prompts; the 10 s image row is still-camera prompts.

10 s text check: 5 pan and tracking clips. The background is as steady as with full steps (ratio 0.92, worst pair 1.03) and no figure is doubled or ghosted, but the pan frames are softer (sharpness 0.995 of full steps by gradient, 0.967 by fine detail) and VBench imaging confirms it: <a> -> <b>; subject <a> -> <b>, background <a> -> <b>. On still prompts it was level (imaging 0.7510 -> 0.7523, 86.9 -> 46.3 s). Sheets: /home/smarton/fasth3/private/t932-stepcache-nt/cam-text10. All verdicts: /home/smarton/fasth3/private/t932-stepcache-nt/VERDICT.txt.

Where the 10 s text clip's time would go: 28 computed steps x 1.73 s + 21 reused x 0.05 s = 49.4 s of 49.65 s denoising, plus 1.56 s for the other stages = 51.2 s against 51.28 s measured.

Gap: the 3.7 s target is the 10 s Turbo clip. Non-Turbo is the 50-step 'Full steps' choice and is not on that row, so the gap table is unchanged (/home/smarton/fasth3/private/gap-table/index.html). Cuts measured but not shipped: 10 s text 86.5 -> 51.3 s and 10 s image 96.1 -> 43.9 s, both softer than full steps.

Off switch for the 6 s cells: MINIMAX_H3_STEP_CACHE=0.
