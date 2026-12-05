**LightX2V frame 0: why Console's first frame reads sharper, and whether our pin stays** (task #1321, part of order o496; state at 04:40 PST 12-05)

Seed 44 of our arms is measured; seeds 42 and 43 and adapter v1.2 are not rendered yet (a disk line in my spec, see the end). Console's three clips and our three served clips are measured. An AI looked at the crops; no person has looked.

**1. What Console runs that makes its frame 0 read sharper than the input: nothing that sharpens**
- Console shows a frame 0 the model rendered. We replace ours by the user's picture (the pin). The model redraws the picture about 20% crisper on this measure, on our side too: our own rendered frame 0 reads 1.21, the pinned one 1.05.
- 0.12 of Console's 1.34 is a measuring effect. The test picture (ex4 first.jpg, 1920x1088) has a hard vertical line in its last columns on the right. Console (tt-metal main) stretches the whole picture to 1344x768 and the line stays in every frame of its clip. Serving scales and cuts 6 columns from each side, and the measure's reference picture is that crop, so it has no line. With a 16-pixel margin left out Console's frame 0 reads 1.22 on all three seeds; our clips read the same with or without the margin.
- Like for like (Console's export recipe, margin left out): Console's frame 0 1.22, ours rendered 1.26, ours pinned 1.05.
- The same line lifts Console's later frames: 1.37 / 1.48 / 1.41 at frames 8 / 24 / 120 is 1.25 / 1.37 / 1.27 with the margin left out. Our served LightX2V reads 1.53 / 1.65 / 1.88 either way. So after frame 0 our LightX2V carries more detail than Console's, not less, and the line to reach is about 1.3 rather than 1.40.

**2. Rows.** Hedgehog ex4, 10 s, 1344x768. Detail = the chat's measure (fixed perframe.py, true units) against the start picture. "Ours" = base H3 + LightX2V v1.3, seed 44, rendered 02:28 PST 12-05 on blx04 (job 707 of task #1299, [ltx-rt 1f60777b73a1](https://github.com/tenstorrent/tt-metal/commit/1f60777b73a1718de9c4b0f5ce8f29cd6f610751), serving's settings for LightX2V), frames kept lossless, then exported on the CPU with a copy of serving's functions at x264 veryfast crf 17, mbtree=0. "Served" = the chat's lx-s4x.mp4. "Console" = the chat's ttc-s4x.mp4 (adapter v1.2).

```
detail, frames                0     1     4     8     24    120  | f8/f0 | frame 0: level, PCC, PSNR dB
ours pin + level match        1.04  1.22  1.30  1.51  1.67  1.98 | 1.45  | +0.02  0.9998  49.5
ours level match, no pin      1.21  1.23  1.36  1.51  1.67  1.97 | 1.25  | -0.38  0.9974  37.8
ours raw                      1.21  1.23  1.36  1.51  1.67  1.97 | 1.25  | -1.38  0.9974  37.2
ours raw, crf 23 ultrafast    1.27  1.34  1.51  1.67  1.87  2.19 | 1.31  | -1.39  0.9973  37.0
ours raw, Console's export    1.27  1.28  1.35  1.46  1.62  1.97 | 1.15  | -1.36  0.9972  37.0
Console seed 44               1.34  1.31  1.34  1.46  1.46  1.39 | 1.09  | -1.65  0.9360  24.1
Console seed 42               1.34  1.27  1.20  1.33  1.54  1.43 | 0.99  | -1.57  0.9350  24.0
Console seed 43               1.34  1.29  1.29  1.32  1.45  1.42 | 0.98  | -1.51  0.9350  24.0
served seed 44                1.05  1.19  1.23  1.38  1.54  1.79 | 1.32  | -0.65  0.9998  47.1
served seed 42                1.05  1.32  1.56  1.68  1.70  1.72 | 1.60  | -0.65  0.9998  47.1
served seed 43                1.05  1.21  1.38  1.53  1.71  2.13 | 1.46  | -0.65  0.9998  47.1
```
Console's clip header says x264 superfast, film tune, crf 23 (not ultrafast): that is the "Console's export" row. Ultrafast turns x264's deblocking off, so its row counts block edges as detail. Console's PCC of 0.936 is against our cropped picture; against the stretched picture it is 0.9965.

```
detail, frames 0 8 24 120     whole frame            | 16-pixel margin left out
Console seed 44               1.34 1.46 1.46 1.39    | 1.22 1.35 1.34 1.28
Console seed 42               1.34 1.33 1.54 1.43    | 1.21 1.21 1.43 1.26
Console seed 43               1.34 1.32 1.45 1.41    | 1.22 1.20 1.34 1.28
Console, mean                 1.34 1.37 1.48 1.41    | 1.22 1.25 1.37 1.27
served, mean of 3 seeds       1.05 1.53 1.65 1.88    | 1.05 1.53 1.66 1.89
ours no pin, seed 44          1.21 1.51 1.67 1.97    | 1.21 1.52 1.68 1.98
ours raw, Console's export    1.27 1.46 1.62 1.97    | 1.26 1.46 1.63 1.98
```

```
fur window (176 px), frames   hair scale 0 1 4 8 24 120          | edge scale 0 1 4 8 24 120
ours pin + level match        1.08  1.56  2.06  1.99  2.01  3.44 | 0.99  1.18  1.35  1.64  1.63  2.39
ours no pin / raw             1.14  1.11  1.86  1.94  1.99  3.49 | 1.00  1.11  1.32  1.64  1.62  2.40
ours raw, Console's export    1.22  1.19  1.58  1.83  1.86  3.39 | 0.98  1.10  1.25  1.56  1.56  2.37
Console seed 44               1.09  1.09  1.24  2.38  2.17  1.65 | 0.94  1.05  1.06  2.08  1.81  1.31
Console seed 42               1.17  1.00  1.04  2.16  2.37  1.28 | 0.94  0.98  0.88  1.93  1.81  1.05
Console seed 43               1.09  0.96  1.18  1.58  2.02  1.42 | 0.93  0.96  0.96  1.36  1.50  1.10
served seed 44                1.08  1.49  1.96  1.64  1.79  2.48 | 0.99  1.12  1.20  1.44  1.53  1.83
served seed 42                1.08  2.19  2.07  1.73  1.56  2.25 | 0.99  1.69  1.68  1.49  1.36  1.43
served seed 43                1.08  1.85  1.73  1.61  1.46  3.07 | 0.99  1.36  1.30  1.45  1.20  1.79
```
The subject moves through this window, so the later frames compare different content; frames 0 and 1 are the like-for-like ones.

```
                              level offset 0 8 24 120 (grey levels) | flicker 0-24: text, leaves | whole clip
ours pin + level match        +0.02  +1.10  +0.44  -1.20            | 0.45  0.62 | 0.24  0.21
ours level match, no pin      -0.38  +1.09  +0.44  -1.20            | 0.29  0.48 | 0.22  0.19
ours raw                      -1.38  +0.09  -0.56  -2.20            | 0.28  0.48 | 0.22  0.19
ours raw, Console's export    -1.36  -0.01  -0.51  -2.11            | 0.21  0.44 | 0.13  0.14
Console seed 44               -1.65  -0.40  -1.90  -4.07            | 0.17  0.64 | 0.18  0.21
Console seed 42               -1.57  -0.14  -1.49  -2.31            | 1.27  1.09 | 1.40  0.79
Console seed 43               -1.51  -0.27  -1.75  -2.57            | 0.92  0.91 | 0.89  0.53
served seed 44                -0.65  +0.06  -0.68  -2.06            | 0.40  0.54 | 0.23  0.20
served seed 42                -0.65  +1.24  +1.36  +0.28            | 1.71  1.11 | 1.81  0.81
served seed 43                -0.65  -0.10  -0.92  -2.56            | 0.47  0.75 | 0.25  0.24
```
Flicker is first.py's still-window figure on first.py's own grey scale (1.164 times stored-Y units). On seed 42 the two windows are not still in either Console's or our clip.

Change from frame 0 to frame 1 (mean absolute change of Y): ours with the pin 2.91, without 2.95; Console 1.81 to 2.16; served 2.46 to 4.31.

**3. What the pin does (seed 44)**
- The rise in detail after the start is the model's own, with or without the pin: 1.21, 1.51, 1.67, 1.97 at frames 0, 8, 24, 120 without it. The pin does not cause it and dropping the pin does not remove it. From frame 8 on the two arms are the same clip.
- The pin adds a step in detail between frames 0 and 1 (1.04 to 1.22), raises the flicker of the still windows over frames 0-24 (0.45 / 0.62 against 0.29 / 0.48) and, in the crops, leaves a faint outline of the picture's open mouth in frames 1 and 2, where the model has already closed the mouth (the pin adds "picture minus rendered frame 0" to frames 1-7 with a fade).
- The jump from frame 0 to frame 1 is the model's, not the pin's (2.91 against 2.95).
- Without the pin frame 0 is no longer the user's picture: PSNR 37.8 dB against it instead of 49.5, about 0.4 grey levels darker after the level match, 1.4 without it.

**4. Recommendation**
- Ship no change now: the pin stays for LightX2V. By the rule I wrote before reading any clip (RULE-PIN.txt, 03:30 PST), dropping the pin needs 2 of 3 seeds, and seed 44 does not vote to drop it: the pin's step is there (detail at frame 8 over frame 0 is 1.45), but without the pin the same ratio is still 1.25 against a limit of 1.225, so dropping it would not flatten the start enough. The other two parts hold (frame 0 without the pin is close to the picture; flicker is lower).
- The pin is not why Console reads sharper after the first frame: Console does not, see 1.
- If seeds 42 and 43 vote to drop it, the setting is serving's test option `nopin` (ltx_server/h3.py line 511 at [ltx-server main aca13af825f1](https://github.com/smartonTT/ltx-server/commit/aca13af825f1)) made the default for h3-fast user jobs: the level match stays, the pin goes. That change is sulphur's; nothing changed on a serving box from this task.
- Adapter v1.2 against v1.3: not rendered yet, so no answer from our own device. Console's clips are v1.2 on tt-metal main, and they read lower than ours at frames 8, 24, 120.

**5. Two things in the chat's tools**
- perframe.py and first.py read our served clips one frame late. The served mp4 has an audio stream that starts at -0.032 s; ffmpeg's default decode then returns 244 frames with frame 0 twice. Adding `-map 0:v:0 -vsync passthrough` to the decode gives the 243 real frames. Console's clips are not affected. With the right frames our served row is 1.53 / 1.65 / 1.88 at frames 8 / 24 / 120; read one frame late it is 1.51 / 1.63 / 1.95, which matches the estimate from the old scale (1.51 / 1.64 / 1.95).
- The reference picture should match each clip's own picture handling (crop for ours, stretch for Console), or the measure should leave a 16-pixel margin out.
- Agreement of my measure with the fixed perframe.py, shown on Console seed 44: 1.34 1.31 1.34 1.46 1.46 1.39 from both. One detail column is kept. Tool sha256: perframe.py b0b87a0e409b..., first.py c743bdcf3acc..., bands.py 63c6423e9846...

**6. Seconds per clip**
No job of mine ran, so I have no steady figure of my own. Job 707's log holds one clip, the job's first: 78.4 s with set-up on a loaded host, 2.27 s per steady forward, decode 4.1 s (1.7 s on the device). The chat's own rows have our served LightX2V at 11.4 / 14.6 s; Console's 22 s submit to done is the figure I was given.

**7. Not done, and why**
- Our seeds 42 and 43 and the v1.2 arm need device jobs. My spec says to stop when /home/smarton/fasth3/data reads 1080 G or more; it read 1082 G at 03:34 PST and 1109 G at 04:32 PST. The harness's own check allows 1300 G and /home has 1.9 T free. I submitted nothing and wrote nothing there.
- Needed: about 1.2 G of lossless frames for three seeds with v1.3 (one job, one model load), and about 40 G for a converted v1.2 weight file (a second job; the v1.2 file itself is on blx04).

**Files** (blx04): page /home/smarton/fasth3/private/lx-frame0-pin/page-s44/index.html (pin, no pin, raw, raw at Console's export, Console; each difference video under its colour video; fur crops at 2x). Rule, tables and findings in /home/smarton/fasth3/private/lx-frame0-pin/ (RULE-PIN.txt, tables.txt, inside.txt, resize.txt, jump.txt, FINDINGS-s44.txt). Scripts and rows in /home/smarton/fasth3/tt-metal/tt-project/t1321/ (local commits 57b2e05b459b, f5785c084fd6 and 0272b5d98a5e on branch fasth3-opt; not on GitHub).

For the 03:38 PST order: I used the fixed tools, all figures are in true units, one detail column, our own row was measured again instead of divided, and 1.40 is taken as the chat's line (with what the margin does to it in 1).
