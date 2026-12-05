**LightX2V frame 0: the pin, Console's first frame, adapter v1.2 against v1.3** (task #1321, order o496; state at 07:54 PST 12-05, final)

Hedgehog start picture ex4, 10 s (243 frames), 1344x768, seeds 44, 42, 43, base H3 + LightX2V (4 forwards) as serving runs it, rendered on blx04. Detail = the chat's measure (fixed perframe.py, true units) as a share of the start picture's.

**Recommendation**
1. The pin stays. By the rule written before any clip, 0 of 3 seeds vote to drop it. Without the pin the clip still sharpens over its first 8 frames (detail at frame 8 over frame 0: 1.25 / 1.43 / 1.35 without the pin, 1.45 / 1.59 / 1.54 with it; seeds 44 / 42 / 43), so dropping the pin would not remove the ramp. The rule's other three parts pass: without the pin frame 0 still is the picture (level -0.38 / +0.18 / +0.47 grey levels, PCC 0.997 / 0.997 / 0.997), is not softer than it, and flickers no more. The level match is not needed for frame 0 by the rule either (raw frame 0 is -1.38 / -1.82 / -1.53 grey levels off, limit 2.0).
2. One thing around the pin to fix, from the look and outside the rule: the pin's 8-frame hand-off leaves a faint outline of the picture (the edge of the mouth) standing still over frames 1-4 while the hedgehog moves, on all three seeds. The export without the pin does not show it. A shorter hand-off is the thing to try; that change is sulphur's and is not measured here.
3. Console sharpens nothing. Its frame 0 is a frame the model rendered; ours is the user's picture. On our stack a rendered frame 0 reads 1.21 / 1.15 / 1.20 times the picture as well, and 1.27 / 1.21 / 1.26 at crf 23, against Console's 1.34 / 1.34 / 1.34. Of Console's figure 0.12 is a line at the right edge of the test picture, which Console's stretch keeps and our crop cuts: with a 16-pixel margin left out Console reads 1.22 / 1.22 / 1.22 and ours 1.27 / 1.21 / 1.26. So: a rendered frame 0, which we replace by the picture.
4. Against the complaint that ours is blurrier than Console: on this scene it is not after the first frames. Mean detail of frames 8, 24, 120: ours as served 1.57 / 1.70 / 1.79, Console 1.44 / 1.43 / 1.40 (whole frame, MARGIN=0); with the 16-pixel border left out (MARGIN=16) ours 1.57 / 1.70 / 1.80, Console 1.32 / 1.30 / 1.27. Console reads higher only at the start, where ours shows the picture and the hand-off: with the margin out at frame 0 only (1.22 / 1.22 / 1.22 against 1.04 / 1.04 / 1.04); whole frame also at frame 1, and up to frame 8 on seed 44. My Console rows at MARGIN=16 average over the seeds to the chat's blur line (1.25 / 1.37 / 1.27 at frames 8 / 24 / 120); ours as served is above it at each of these frames on every seed (lowest 1.38 / 1.54 / 1.71). One scene, three seeds.
5. Speed: 11.3-11.5 s on the device per warm clip (blx04 job 733: 4 forwards 9.3-9.5 s, VAE decode 1.3 s, audio 0.4 s; no export or upload in it), 155.6 s for a process's first clip with its set-up, 127.4 s model load. Console: 22 s from submit to done (the figure I was given; a wider span than ours).
6. Adapter v1.2 (Console's file) against v1.3, on our stack from the same start noise: v1.3 stays. By the rule v1.2 is softer on 3 of 3 seeds. Mean detail of frames 8, 24, 120: 1.39 / 1.34 / 1.33 against v1.3's 1.72 / 1.75 / 1.98 (-19% / -23% / -32%); hair-scale detail in the fur window 1.97 / 1.75 / 1.58 against 2.47 / 2.26 / 2.54 (-20% / -23% / -38%). Raw exports, MARGIN=0; detail reads the same within 0.02 at MARGIN=16. With v1.2 our stack reads like Console: at Console's export recipe 1.41 / 1.26 / 1.29 against Console's 1.44 / 1.43 / 1.40 at MARGIN=0, and 1.41 / 1.27 / 1.29 against 1.32 / 1.30 / 1.27 at MARGIN=16. Its flicker is near Console's too, most clearly on seed 43 (text window, whole clip: v1.2 0.34 / 1.46 / 1.05, Console 0.18 / 1.40 / 0.89, v1.3 0.22 / 1.97 / 0.22). So the adapter file is what separates our clips from Console's after the first frames, and v1.3 is the sharper of the two. It costs the same time: 11.5 / 11.1 s on the device per warm clip (seeds 42 / 43) against v1.3's 11.5 / 11.3 s, 4 forwards 9.3 s with either file. In the 2x fur crops the v1.2 rows look like Console's rows on all three seeds: softer fur at frame 120 than v1.3, no artifact that v1.3 lacks. VBench was not run: the rule asks for it only if v1.2 reads sharper. Rendered 07:29-07:30 PST 12-05 in blx04 job 757 with Console's own file (minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors, sha256 c3d4a2cf618e..., on blx04), merged into base H3 at strength 1.0 as serving merges v1.3.

**Who looked:** an AI (this task's worker), at the page's 2x fur crops of frames 0, 1, 2, 4, 8 and 0, 8, 24, 120 on all three seeds, the v1.2 row with them. No person has looked.

**Rows**
Columns: detail at frames 0 1 4 8 24 120 | frame 8 over frame 0 | frame 0: level offset (grey levels), PCC, PSNR dB | still-area flicker over frames 0-24: text, leaves | whole clip: text, leaves | mean of frames 8, 24, 120: detail, hair-scale detail in the fur window. Rows are whole frame (MARGIN=0) unless marked MARGIN=16 (a 16-pixel border left out, the chat tools' default since 05:09 PST 12-05). Served clip = serving's own clips from the chat's batch.
```
seed 44
pin (as served, my copy)    1.04 1.22 1.30 1.51 1.67 1.98 | 1.45 | +0.02 0.9998 49.47 | 0.45 0.62 | 0.24 0.21 | 1.72 2.48
no pin (level match)        1.21 1.23 1.36 1.51 1.67 1.97 | 1.25 | -0.38 0.9974 37.82 | 0.29 0.48 | 0.22 0.19 | 1.72 2.47
raw (as decoded)            1.21 1.23 1.36 1.51 1.67 1.97 | 1.25 | -1.38 0.9974 37.16 | 0.28 0.48 | 0.22 0.19 | 1.72 2.47
raw, crf 23 ultrafast       1.27 1.34 1.51 1.67 1.87 2.19 | 1.31 | -1.39 0.9973 37.00 | 0.28 0.46 | 0.20 0.16 | 1.91 3.34
raw, Console's recipe       1.27 1.28 1.35 1.46 1.62 1.97 | 1.15 | -1.36 0.9972 36.99 | 0.21 0.44 | 0.13 0.14 | 1.68 2.36
v1.2 raw (as decoded)       1.23 1.21 1.26 1.36 1.38 1.44 | 1.11 | -0.45 0.9968 36.92 | 0.26 0.80 | 0.34 0.35 | 1.39 1.97
v1.2 raw, Console's recipe  1.28 1.26 1.33 1.42 1.44 1.37 | 1.11 | -0.44 0.9966 36.79 | 0.14 0.72 | 0.20 0.24 | 1.41 2.05
Console, MARGIN=0           1.34 1.31 1.34 1.46 1.46 1.39 | 1.09 | -1.65 0.9360 24.11 | 0.17 0.64 | 0.18 0.21 | 1.44 2.06
Console, MARGIN=16          1.22 1.19 1.22 1.35 1.34 1.28 | 1.11 |
served clip, MARGIN=0       1.05 1.19 1.23 1.38 1.54 1.79 | 1.32 | -0.65 0.9998 47.13 | 0.40 0.54 | 0.23 0.20 | 1.57 1.97
served clip, MARGIN=16      1.04 1.19 1.24 1.38 1.54 1.80 | 1.32 |
seed 42
pin (as served, my copy)    1.04 1.24 1.51 1.66 1.70 1.88 | 1.59 | +0.02 0.9998 49.47 | 1.80 1.14 | 1.98 0.87 | 1.75 2.27
no pin (level match)        1.15 1.19 1.48 1.65 1.70 1.89 | 1.43 | +0.18 0.9973 37.81 | 1.74 1.10 | 1.98 0.87 | 1.75 2.25
raw (as decoded)            1.15 1.19 1.48 1.65 1.70 1.89 | 1.43 | -1.82 0.9973 36.65 | 1.73 1.09 | 1.97 0.87 | 1.75 2.26
raw, crf 23 ultrafast       1.21 1.33 1.68 1.91 2.09 2.48 | 1.57 | -1.84 0.9972 36.49 | 1.85 1.15 | 2.17 0.93 | 2.16 3.40
raw, Console's recipe       1.21 1.19 1.48 1.50 1.66 1.77 | 1.23 | -1.81 0.9972 36.49 | 1.61 1.02 | 1.89 0.80 | 1.64 2.16
v1.2 raw (as decoded)       1.24 1.19 1.20 1.33 1.34 1.36 | 1.08 | -0.62 0.9967 36.70 | 1.42 1.23 | 1.46 0.83 | 1.34 1.75
v1.2 raw, Console's recipe  1.29 1.21 1.17 1.24 1.28 1.27 | 0.96 | -0.60 0.9966 36.58 | 1.32 1.14 | 1.36 0.75 | 1.26 1.58
Console, MARGIN=0           1.34 1.27 1.20 1.33 1.54 1.43 | 0.99 | -1.57 0.9350 24.03 | 1.27 1.09 | 1.40 0.79 | 1.43 1.94
Console, MARGIN=16          1.22 1.15 1.08 1.21 1.43 1.26 | 0.99 |
served clip, MARGIN=0       1.05 1.32 1.56 1.68 1.70 1.72 | 1.60 | -0.65 0.9998 47.13 | 1.71 1.11 | 1.81 0.81 | 1.70 1.84
served clip, MARGIN=16      1.04 1.32 1.57 1.68 1.71 1.71 | 1.61 |
seed 43
pin (as served, my copy)    1.04 1.22 1.44 1.61 1.94 2.36 | 1.54 | +0.02 0.9998 49.47 | 0.46 0.80 | 0.25 0.24 | 1.97 2.55
no pin (level match)        1.20 1.24 1.49 1.62 1.94 2.36 | 1.35 | +0.47 0.9974 37.80 | 0.32 0.71 | 0.23 0.23 | 1.98 2.53
raw (as decoded)            1.20 1.24 1.49 1.62 1.94 2.36 | 1.35 | -1.53 0.9974 37.01 | 0.31 0.71 | 0.22 0.23 | 1.98 2.54
raw, crf 23 ultrafast       1.26 1.34 1.64 1.79 2.12 2.59 | 1.42 | -1.55 0.9972 36.85 | 0.31 0.69 | 0.20 0.20 | 2.17 3.38
raw, Console's recipe       1.25 1.28 1.48 1.55 1.88 2.29 | 1.24 | -1.52 0.9972 36.87 | 0.23 0.64 | 0.13 0.17 | 1.91 2.33
v1.2 raw (as decoded)       1.23 1.20 1.23 1.27 1.35 1.38 | 1.04 | -0.41 0.9966 36.72 | 1.17 1.07 | 1.05 0.60 | 1.33 1.58
v1.2 raw, Console's recipe  1.29 1.22 1.28 1.18 1.38 1.30 | 0.91 | -0.39 0.9965 36.59 | 1.05 0.97 | 0.94 0.53 | 1.29 1.53
Console, MARGIN=0           1.34 1.29 1.29 1.32 1.45 1.42 | 0.98 | -1.51 0.9350 24.04 | 0.92 0.91 | 0.89 0.53 | 1.40 1.67
Console, MARGIN=16          1.22 1.16 1.17 1.20 1.34 1.28 | 0.98 |
served clip, MARGIN=0       1.05 1.21 1.38 1.53 1.71 2.13 | 1.46 | -0.65 0.9998 47.13 | 0.47 0.75 | 0.25 0.24 | 1.79 2.04
served clip, MARGIN=16      1.04 1.22 1.38 1.54 1.72 2.15 | 1.47 |
```
Console's recipe = x264 superfast, film tune, crf 23, as its clip header says; the rule's crf 23 ultrafast row counts block edges as detail. Console's PCC and PSNR at frame 0 are low because it stretches the picture where we crop it. Our rows read the same with the margin left out (within 0.02). The served clips read -0.65 grey levels and 47.1 dB at frame 0 where my copy of serving's pin reads +0.02 and 49.5 dB: a difference in the export I did not track down.

**The rule** (RULE-PIN.txt, written 03:30 PST 12-05 before any clip, sha256 87d39df8551d...): a seed votes to drop the pin only if (a) the pin export shows a step, frame 8 over frame 0 at least 1.15; (b) the export without the pin has at most half that step; (c) its frame 0 stays the picture (level within 2.0, PCC at least 0.98, detail and fur detail at least 0.90); (d) its flicker over frames 0-24 is not higher by more than 0.07. Dropping needs 2 of 3 seeds and a look. Result: (a) yes, (b) no, (c) yes, (d) yes on every seed. Console's frame 0: 'a rendered frame 0' if our raw crf 23 frame 0 is within 10% of Console's on 2 of 3 seeds: -5.2% / -9.2% / -6.3%, 3 of 3. v1.2 is 'sharper' if mean detail and fur detail of frames 8, 24, 120 are each 10% above v1.3's on 2 of 3 seeds, and 'the better file to serve' only if flicker, level and VBench hold and a look finds no new artifact; 'softer' if each is 10% below. Result: softer on 3 of 3 seeds, v1.3 stays.

**Files** (blx04): page `/home/smarton/fasth3/private/lx-frame0-pin/index.html` (per seed: pin, no pin, raw, raw v1.2, raw at Console's recipe, Console; the difference video under each colour video; 2x fur crops). Beside it `tables3.txt` (all tables: detail whole frame and margin out, hair and edge scale in the fur window and on the whole frame, level, flicker), `decide3.txt`, `check-perframe3.txt` (my detail column against the chat's perframe.py on seed 44: equal within 0.01), `RULE-PIN.txt`. Rendered on blx04, tree [1f60777b73a1](https://github.com/tenstorrent/tt-metal/commit/1f60777b73a1718de9c4b0f5ce8f29cd6f610751) (on ltx-rt): adapter v1.3 (sha256 97b775707bb5...) 05:14-05:15 PST 12-05 in job 733, adapter v1.2 07:29-07:30 PST in job 757. Tools: the chat's perframe.py 21c036a2dd36... (it changed once more at 05:58 PST; the re-check on seed 44 at 07:34 PST gives the same figures as at 05:29 PST), bands.py e0f68d664f08..., first.py c743bdcf3acc...; every figure here was read after 05:15 PST 12-05. Nothing changed on a serving box. Step 0 (the file list of run 4807) is answered: run 4837 rebuilt the list, 32 names, and no file that is not ours was a write target.
